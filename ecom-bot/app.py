import os
import json
import re
from dotenv import load_dotenv

load_dotenv()

import logging
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.messages import AIMessage
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.runnables import RunnableLambda, RunnableBranch
from langchain_openai import ChatOpenAI
import openai
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_logs_dir(path: str = "logs") -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def extract_usage_from_message(msg: Any) -> Dict[str, int]:
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    # 1) AIMessage.response_metadata
    meta = getattr(msg, "response_metadata", None) or {}
    pt = meta["token_usage"].get("prompt_tokens")
    ct = meta["token_usage"].get("completion_tokens")
    tt = meta["token_usage"].get("total_tokens")
    # иногда total отсутствует — посчитаем
    try:
        pt = int(pt)
        ct = int(ct)
        tt = int(tt) if tt else int(pt) + int(ct)
    except Exception:
        pt, ct, tt = 0, 0, 0
    usage = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": tt}

    return usage


@dataclass
class SessionUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, u: Dict[str, int]) -> None:
        self.prompt_tokens += int(u.get("prompt_tokens", 0))
        self.completion_tokens += int(u.get("completion_tokens", 0))
        self.total_tokens += int(u.get("total_tokens", 0))


class SessionJsonlLogger:
    def __init__(self, session_id: str, model_name: str, logs_dir: str = "logs"):
        self.session_id = session_id
        self.model_name = model_name
        self.logs_dir = ensure_logs_dir(logs_dir)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = self.logs_dir / f"session_{session_id}_{ts}.jsonl"
        self.usage_total = SessionUsage()

        # стартовая запись
        self._write({
            "type": "session_start",
            "ts": utc_iso(),
            "session_id": session_id,
            "model_name": model_name,
        })

    def _write(self, obj: Dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def log_user(self, text: str) -> None:
        self._write({
            "type": "message",
            "ts": utc_iso(),
            "role": "user",
            "content": text,
        })

    def log_assistant(self, text: str, usage: Dict[str, int], meta: Optional[Dict[str, Any]] = None) -> None:
        self.usage_total.add(usage)
        self._write({
            "type": "message",
            "ts": utc_iso(),
            "role": "assistant",
            "content": text,
            "usage": usage,
            "meta": meta or {},
        })

    def log_error(self, err_type: str, err_msg: str) -> None:
        self._write({
            "type": "error",
            "ts": utc_iso(),
            "error_type": err_type,
            "error": err_msg,
        })

    def close(self, reason: str = "normal_end") -> None:
        self._write({
            "type": "session_end",
            "ts": utc_iso(),
            "reason": reason,
            "usage_total": asdict(self.usage_total),
        })


# Создаём класс для CLI-бота
class Shoply():
    def __init__(self, model_name):
        #Получаем промпт с FAQ (RAG еще не изучался в курсе):
        self.system_prompt = self._get_system_prompt()

        # Получаем orders
        self.orders = self._get_orders()

        # Модель-заглушка, отвечающая на команду /order
        self.order_model = RunnableLambda(self.get_orders_info)

        # Создаём модель
        self.chat_model = ChatOpenAI(
            model_name=model_name,
            temperature=0.7,
            request_timeout=15
        )

        # Создаём Хранилище истории
        self.store = {}

        # Создаем шаблон промпта
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", self.system_prompt),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{question}"),
        ])

        # Создаем ветки: 1-я для команды /order, вторая для генеративного ответа
        self.branch = RunnableBranch(
            (self._is_order_command, self.order_model),
            self.chat_model
        )
        # Создаём цепочку
        self.chain = self.prompt | self.branch

        # Создаём цепочку с историей
        self.chain_with_history = RunnableWithMessageHistory(
            self.chain,  # Цепочка с историей
            self.get_session_history,  # метод для получения истории
            input_messages_key="question",  # ключ для вопроса
            history_messages_key="history",  # ключ для истории
        )

    @staticmethod
    def _get_system_prompt():
        with open("data/system_prompt.txt", "r") as f:
            system_prompt = f.read()
        with open("data/faq.json", "r") as f:
            faq_str = f.read()
        faq = json.loads(faq_str)
        for pair in faq:
            system_prompt += f"\nВопрос: {pair['q']}\nОтвет: {pair['a']}\n"
        return system_prompt

    @staticmethod
    def _get_orders():
        with open("data/orders.json", "r") as f:
            orders = json.loads(f.read())
        return orders

    @staticmethod
    def _is_order_command(prompt: ChatPromptValue):
        user_msg = prompt.messages[-1].content
        return user_msg.strip().startswith("/order")

    @staticmethod
    def _get_order_id(x: str) -> str:
        match = re.search(r'/order\s+(.+)', x)
        order_id = match.group(1) if match else ""
        return order_id

    def get_orders_info(self, prompt: ChatPromptValue):
        user_msg = prompt.messages[-1].content
        order_id = self._get_order_id(user_msg)
        order_info = self.orders.get(order_id, None)
        if order_info is None:
            content = "Извините, я не могу найти заказ с таким номером. Проверьте и попробуйте еще раз"
        else:
            content = ""
            for key, value in order_info.items():
                content += f"{key}: {value}\n"
        return AIMessage(
            content=content,
            response_metadata={
                "token_usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            },
        )

    # Метод для получения истории по session_id
    def get_session_history(self, session_id: str):
        if session_id not in self.store:
            self.store[session_id] = InMemoryChatMessageHistory()
        return self.store[session_id]

    def __call__(self, session_id):
        session_logger = SessionJsonlLogger(session_id=session_id, model_name=self.chat_model.model_name,
                                            logs_dir="logs")
        print(
            "Чат-бот запущен! Можете задавать вопросы. \n - Для выхода введите 'выход'.\n - Для очистки контекста введите 'сброс'.\n")
        while True:
            try:
                user_text = input("Вы: ").strip()
                session_logger.log_user(user_text)
            except (KeyboardInterrupt, EOFError):
                print("\nБот: Завершение работы.")
                break
            if not user_text:
                continue

            msg = user_text.lower()
            if msg in ("выход", "стоп", "конец"):
                print("Бот: До свидания!")
                session_logger.close(reason="user_exit")
                break
            if msg == "сброс":
                if session_id in self.store:
                    del self.store[session_id]
                print("Бот: Контекст диалога очищен.")
                continue

            try:
                response = self.chain_with_history.invoke(
                    {"question": user_text},
                    {"configurable": {"session_id": session_id}}
                )
            except openai.APITimeoutError as e:
                session_logger.log_error(f"[error] {e}")
                print("Бот: [Ошибка] Превышено время ожидания ответа.")
                continue
            except openai.APIConnectionError as e:
                session_logger.log_error(f"[error] {e}")
                print("Бот: [Ошибка] Не удалось подключиться к сервису LLM.")
                continue
            except openai.AuthenticationError as e:
                session_logger.log_error(f"[error] {e}")
                print("Бот: [Ошибка] Проблема с API‑ключом (неавторизовано).")
                session_logger.close(reason="auth_error")
                break  # здесь можно завершить, т.к. дальнейшая работа бессмысленна
            except Exception as e:
                session_logger.log_error(f"[error] {e}")
                print(f"Бот: [Неизвестная ошибка] {e}")
                continue

            # Форматируем и выводим ответ
            bot_reply = response.content.strip()
            usage = extract_usage_from_message(response)
            session_logger.log_assistant(bot_reply, usage=usage)
            print(f"Бот: {bot_reply}")


if __name__ == "__main__":
    model = os.getenv("OPENAI_API_MODEL", "gpt-4.1-nano")

    bot = Shoply(
        model_name=model
    )
    bot("user_123")