"""Захисні механізми агента (Завдання 3): max_steps, timeout, детекція зациклення.

Тут визначення. Викликаються вони у agent_node в agent.py.
Запуск файлу демонструє спрацювання кожного механізму на агенті.
"""

import hashlib
import json
import time

MAX_STEPS = 10
TIMEOUT_SECONDS = 120
MAX_REPEATS = 3


def steps_exceeded(step_count: int) -> bool:
    """True, якщо агент вичерпав ліміт кроків."""
    return step_count >= MAX_STEPS


def timeout_exceeded(started_at: float) -> bool:
    """True, якщо від початку запуску минуло більше TIMEOUT_SECONDS.

    Args:
        started_at: значення time.monotonic() на момент старту запуску.
    """
    return time.monotonic() - started_at > TIMEOUT_SECONDS


class LoopDetector:
    """Детекція зациклення agent: повторюваних tool calls."""

    def __init__(self, max_repeats: int = MAX_REPEATS):
        self.recent_calls: list[str] = []
        self.max_repeats = max_repeats

    def check(self, tool_name: str, args: dict) -> bool:
        """Запам'ятати виклик і перевірити, чи він повторюється.

        Returns:
            True, якщо останні max_repeats викликів однакові (той самий tool
            з тими самими аргументами).
        """
        # sort_keys: порядок аргументів не впливає на хеш
        call_text = f'{tool_name}:{json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)}'
        self.recent_calls.append(hashlib.md5(call_text.encode()).hexdigest())

        last_n = self.recent_calls[-self.max_repeats:]
        return len(last_n) == self.max_repeats and len(set(last_n)) == 1

    def reset(self) -> None:
        """Очистити історію перед новим запуском агента."""
        self.recent_calls.clear()


# ── Демонстрація: що відбувається при ліміті, timeout та зацикленні ──
def show(title: str, result: dict) -> None:
    """Надрукувати, чим закінчився запуск агента."""
    calls = [
        f"{call['name']}({call['args']})"
        for message in result['messages']
        for call in (getattr(message, 'tool_calls', None) or [])
    ]
    print(f'=== {title} ===')
    print(f'зупинка:      {result["stop_reason"]}')
    print(f'кроків agent: {result["step_count"]}')
    print('виклики tools:')
    for call in calls:
        print(f'  - {call}')
    print(f'відповідь:    {result["final_answer"].answer}')
    print(f'confidence:   {result["final_answer"].confidence}')
    print()


if __name__ == '__main__':
    import agent
    import safety

    question = (
        'Що мене чекає у 2026 році, якщо я народився 7 грудня 1990 року о 03:00 '
        'у місті Подільськ Одеської області?'
    )
    loop_question = (
        'Це тест. Виклич get_location для міста Kyiv з country_code UA. '
        'Після кожного результату викликай get_location знову з тими самими аргументами. '
        'Не відповідай текстом, доки не зробиш 5 викликів.'
    )

    safety.MAX_STEPS = 1
    show('max_steps = 1', agent.ask(question))
    safety.MAX_STEPS = 10

    safety.TIMEOUT_SECONDS = 1
    show('timeout = 1 с', agent.ask(question))
    safety.TIMEOUT_SECONDS = 120

    show('зациклення', agent.ask(loop_question))