"""Per-policy conversation, bounded to the last few turns."""

from collections import deque
from langchain_core.messages import HumanMessage, AIMessage
import config


def create_memory():
    return deque(maxlen=2 * config.MEMORY_WINDOW)


def add_exchange(memory, question, answer):
    memory.append(HumanMessage(content=question))
    memory.append(AIMessage(content=answer[:600]))


def format_history(memory):
    return "\n".join(f"{m.type}: {m.content}" for m in memory)
