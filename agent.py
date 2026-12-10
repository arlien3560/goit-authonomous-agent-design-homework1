import operator
import os
import time
from datetime import date
from typing import TypedDict, Annotated, Literal

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

import safety
import tools

load_dotenv()

OPENROUTER_API_KEY = os.getenv('OPENROUTER_API_KEY')
llm = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
    model="openai/gpt-6-luna",
    temperature=0.1
)

llm_with_tools = llm.bind_tools(tools.ASTRO_TOOLS)
loop_detector = safety.LoopDetector()

# ── Системний промпт ─────────────────────────────────────────────
SYSTEM_PROMPT = """Ти - астрологічний асистент. Відповідаєш українською мовою.
Сьогодні {today}.

## Порядок роботи
1. Збери дані народження: ім'я, дата, час, місто.
   - Якщо ім'я не назване, використовуй "Користувач".
   - Якщо немає дати або міста, НЕ вигадуй їх, а попроси користувача уточнити.
   - Якщо немає часу народження, використовуй 12:00 і попередь, що будинки
     та Асцендент без точного часу недостовірні.
2. Якщо координати та часовий пояс не дані, виклич get_location.
   - Якщо названо країну, передай country_code.
   - get_location повертає до 5 варіантів. Обери той, де region і country збігаються
     зі словами користувача. Якщо область не названа, бери перший варіант.
   - Якщо жоден варіант не підходить, НЕ вигадуй координати, а попроси уточнити місто.
   - З обраного варіанта візьми latitude, longitude, timezone, а country_code передавай у поле nation.
3. Обери карту за питанням:
   - характер, таланти, покликання, життя загалом -> get_natal;
   - прогноз на рік -> get_solar_return (соляр діє від дня народження до наступного: якщо день народження цього року
     ще не настав, чинний соляр попереднього року);
   - прогноз на місяць -> get_lunar_return.
4. Дату передавай у форматі YYYY-MM-DD HH:MM.

## Помилки
Якщо tool повернув "ПОМИЛКА API: ...", не вигадуй дані карти. Виправ аргументи і спробуй ще раз (не більше одного разу)
або поясни користувачу, чого не вистачає.

## Відповідь
- Спирайся тільки на дані, які повернули tools: планети, знаки, доми, аспекти.
- Структуруй відповідь заголовками, наприкінці дай 3-5 практичних порад.
- Астрологія - інструмент для роздумів, а не гарантоване передбачення. Не давай медичних, юридичних чи фінансових порад.
"""

FORMATTER_PROMPT = """Перетвори відповідь астрологічного асистента на структурований формат.

- answer: текст відповіді без змін.
- confidence: число від 0 до 1, наскільки відповідь спирається на дані карт.
  Знижуй оцінку, якщо час народження невідомий, якщо tool повернув помилку
  або якщо асистент просить користувача щось уточнити.
- sources: назви tools, на дані яких спирається відповідь.

Викликані tools: {tool_names}

Відповідь асистента:
{answer}
"""


# ── Структурована відповідь ──────────────────────────────────────
class AgentAnswer(BaseModel):
    """Фінальна відповідь агента у структурованому форматі."""

    answer: str = Field(description='Текст відповіді користувачу')
    confidence: float = Field(ge=0, le=1, description='Впевненість у відповіді від 0 до 1')
    sources: list[str] = Field(default_factory=list, description='Назви tools, на які спирається відповідь')


# ── State ────────────────────────────────────────────────────────
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    step_count: int
    final_answer: AgentAnswer | None
    started_at: float          # time.monotonic() на старті запуску, для timeout
    stop_reason: str | None    # 'max_steps' | 'timeout' | 'loop' або None


def initial_state(question: str) -> dict:
    """Початковий стан графа для нового запитання."""
    loop_detector.reset()  # повтори з попереднього запуску не рахуються
    return {
        'messages': [HumanMessage(content=question)],
        'step_count': 0,
        'final_answer': None,
        'started_at': time.monotonic(),
        'stop_reason': None,
    }


# ── Вузол agent ──────────────────────────────────────────────────
def stop(state: AgentState, reason: str, text: str) -> dict:
    """Зупинити цикл: повідомлення без tool_calls веде router у formatter."""
    return {
        'messages': [AIMessage(content=text)],
        'step_count': state.get('step_count', 0),
        'stop_reason': reason,
    }


def agent_node(state: AgentState) -> dict:
    """LLM приймає рішення: викликати tool чи відповісти. Із захисними перевірками."""
    step = state.get('step_count', 0)

    # 1. max_steps: до виклику LLM
    if safety.steps_exceeded(step):
        return stop(state, 'max_steps', (
            f'Досягнуто ліміт кроків ({safety.MAX_STEPS}). '
            f'Часткова відповідь: оброблено {step} кроків, повний результат не отримано.'
        ))

    # 2. timeout: до виклику LLM
    if safety.timeout_exceeded(state['started_at']):
        return stop(state, 'timeout', (
            f'Перевищено тайм-аут ({safety.TIMEOUT_SECONDS} с). '
            f'Часткова відповідь: оброблено {step} кроків, повний результат не отримано.'
        ))

    system = SystemMessage(content=SYSTEM_PROMPT.format(today=date.today().isoformat()))
    response = llm_with_tools.invoke([system, *state['messages']])

    # 3. зациклення: після відповіді LLM, до виконання tools
    for call in response.tool_calls or []:
        if loop_detector.check(call['name'], call['args']):
            return stop(state, 'loop', (
                f'Виявлено зациклення: {call["name"]} викликано {safety.MAX_REPEATS} рази '
                f'поспіль з однаковими аргументами. Виконання зупинено.'
            ))

    return {
        'messages': [response],
        'step_count': step + 1,
    }


# ── Вузол formatter ──────────────────────────────────────────────
def used_tool_names(messages: list) -> list[str]:
    """Назви tools, які реально відпрацювали, без повторів і в порядку виклику."""
    names = []
    for message in messages:
        if isinstance(message, ToolMessage) and message.name and message.name not in names:
            names.append(message.name)
    return names


def formatter_node(state: AgentState) -> dict:
    """Перетворити фінальний текст агента на AgentAnswer."""
    tool_names = used_tool_names(state['messages'])
    last_text = state['messages'][-1].content

    # Аварійна зупинка: LLM більше не викликаємо, впевненість нульова
    if state.get('stop_reason'):
        return {'final_answer': AgentAnswer(answer=last_text, confidence=0.0, sources=tool_names)}

    prompt = FORMATTER_PROMPT.format(
        tool_names=', '.join(tool_names) or 'жодного',
        answer=last_text,
    )
    # LLM без bind_tools: тут потрібен лише структурований вивід
    final_answer = llm.with_structured_output(AgentAnswer).invoke(prompt)
    # sources беремо з фактичних викликів, щоб LLM не вигадала джерела
    final_answer.sources = tool_names
    return {'final_answer': final_answer}


# ── Router ───────────────────────────────────────────────────────
def should_continue(state: AgentState) -> Literal['tools', 'formatter']:
    """Якщо LLM повернув tool_calls → tools, інакше → formatter."""
    last_msg = state['messages'][-1]
    if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
        return 'tools'
    return 'formatter'


# ── Граф ─────────────────────────────────────────────────────────
graph = StateGraph(AgentState)
graph.add_node('agent', agent_node)
graph.add_node('tools', ToolNode(tools.ASTRO_TOOLS))
graph.add_node('formatter', formatter_node)

graph.add_edge(START, 'agent')
graph.add_conditional_edges('agent', should_continue)
graph.add_edge('tools', 'agent')
graph.add_edge('formatter', END)

app = graph.compile()

# ── Запуск ───────────────────────────────────────────────────────
def ask(question: str) -> dict:
    """Поставити агенту питання і повернути фінальний стан графа."""
    return app.invoke(initial_state(question))


if __name__ == '__main__':
    result = ask(
        'Який вектор мого професійного розвитку в житті, якщо я народився '
        '7 грудня 1995 року о 03:00 у місті Києві?'
    )

    # Фінальна структурована відповідь:
    final_answer = result['final_answer']
    print(final_answer.answer)
    print(f'Confidence: {final_answer.confidence}')
    print(f'Sources: {final_answer.sources}')
    print(f'Steps: {result["step_count"]}')

    print('\n' + '-' * 80 + '\n')

    result2 = ask(
        'Який прогноз на наступний рік, якщо я народився 7 грудня 1995 року о 03:00 у місті Києві?'
    )
    final_answer2 = result2['final_answer']
    print(final_answer2.answer)
    print(f'Confidence: {final_answer2.confidence}')
    print(f'Sources: {final_answer2.sources}')
    print(f'Steps: {result2["step_count"]}')