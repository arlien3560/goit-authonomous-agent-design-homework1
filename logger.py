import json
import time
from datetime import datetime, timezone


class TrajectoryLogger:
    """Логування траєкторії виконання агента."""

    def __init__(self):
        self.steps = []
        self.start_time = time.monotonic()

    def log_step(self, step_num: int, node: str,
                 input_data: str, output_data: str,
                 tool_calls: list = None):
        self.steps.append({
            'step': step_num,
            'node': node,
            'input': input_data[:500],
            'output': output_data[:500],
            'tool_calls': tool_calls or [],
            'timestamp': datetime.now(tz=timezone.utc).isoformat(),
            'elapsed_ms': int((time.monotonic() - self.start_time) * 1000),
        })

    def save(self, filepath: str):
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump({
                'total_steps': len(self.steps),
                'total_time_ms': int((time.monotonic() - self.start_time) * 1000),
                'trajectory': self.steps,
            }, f, ensure_ascii=False, indent=2)
        print(f'Trajectory saved: {filepath} ({len(self.steps)} steps)')


def describe_message(message) -> str:
    """Короткий текстовий опис повідомлення графа для логу."""
    if getattr(message, 'tool_calls', None):
        return '; '.join(
            f"{call['name']}({json.dumps(call['args'], ensure_ascii=False)})"
            for call in message.tool_calls
        )
    if message.type == 'tool':
        return f'{message.name} -> {message.content}'
    return str(message.content)


def run_with_logging(question: str):
    """Запустити агента з agent.py і записати кожен крок графа в TrajectoryLogger.

    Returns:
        (AgentAnswer | None, TrajectoryLogger): структурована відповідь
        вузла formatter та заповнений логер.
    """
    import agent  # імпорт тут, щоб сам TrajectoryLogger не тягнув LLM

    logger = TrajectoryLogger()
    previous_output = question
    final_answer = None
    step = 0

    # Початковий стан збирає agent.initial_state: там є started_at і stop_reason
    updates = agent.app.stream(agent.initial_state(question), stream_mode='updates')
    for update in updates:
        for node, state in update.items():
            messages = state.get('messages', [])
            step += 1
            if state.get('final_answer') is not None:
                # formatter повертає не повідомлення, а AgentAnswer
                final_answer = state['final_answer']
                output = final_answer.model_dump_json()
            else:
                output = ' | '.join(describe_message(m) for m in messages)
            tool_calls = [
                call['name']
                for m in messages
                for call in (getattr(m, 'tool_calls', None) or [])
            ]
            logger.log_step(step, node, previous_output, output, tool_calls)
            previous_output = output

    return final_answer, logger


if __name__ == '__main__':
    answer, logger = run_with_logging(
        'Що мене чекає у 2026 році, якщо я народився 7 грудня 1990 року о 03:00 '
        'у місті Подільськ Одеської області?'
    )
    if answer is None:
        print('Агент не повернув final_answer')
    else:
        print(answer.answer)
        print(f'Confidence: {answer.confidence}')
        print(f'Sources: {answer.sources}')
    print()
    for entry in logger.steps:
        print(f"Крок {entry['step']}: {entry['node']:<6} {entry['elapsed_ms']:>6} мс  "
              f"tools={entry['tool_calls']}  {entry['output'][:120]}")
    logger.save('trajectory.json')