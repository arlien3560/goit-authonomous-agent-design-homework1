"""Прогін агента на тест-кейсах і збереження результатів у test_results.json.

Запуск: python test_runner.py
Потребує OPENROUTER_API_KEY та RAPIDAPI_KEY у .env.

Складність визначається кількістю очікуваних викликів tools:
  simple  = 1 виклик
  medium  = 2-3 виклики
  complex = 4+ викликів
  edge    = 0 викликів (агент має відповісти без tools)

Статус тесту:
  pass    = усі перевірки пройдено (tools, аргументи, текст відповіді)
  fail    = агент відпрацював, але хоча б одна перевірка не пройдена
  partial = спрацював захисний механізм (max_steps / timeout / loop)
  error   = виняток під час запуску
"""

import json
import time
from collections import Counter
from datetime import date

import agent

MEDIUM_MIN_CALLS = 2
COMPLEX_MIN_CALLS = 4


def complexity_of(calls: int) -> str:
    """Рівень складності за кількістю викликів tools."""
    if calls == 0:
        return 'edge'
    if calls < MEDIUM_MIN_CALLS:
        return 'simple'
    if calls < COMPLEX_MIN_CALLS:
        return 'medium'
    return 'complex'


# ── Очікування, що залежать від сьогоднішньої дати ───────────────
TODAY = date.today()


def current_solar_year(month: int, day: int) -> int:
    """Рік чинного соляра: якщо день народження цього року ще не настав, то попередній."""
    return TODAY.year if (TODAY.month, TODAY.day) >= (month, day) else TODAY.year - 1


NEXT_MONTH = TODAY.month % 12 + 1
NEXT_MONTH_YEAR = TODAY.year + (1 if TODAY.month == 12 else 0)

# ── Тест-кейси ──────────────────────────────────────────────────
# expected_tools: усі виклики, які агент МАЄ зробити (з повторами, порядок не важливий).
#   Зайві виклики не провалюють тест, але потрапляють у результат.
#   Порожній список: агент НЕ повинен викликати жодного tool.
# expected_args: {tool: {поле: правило}}; перевірка проходить, якщо хоча б один
#   виклик цього tool задовольняє всі правила. Правило: точне значення,
#   {'approx': x, 'tol': d} або {'in': [...]}.
# answer_contains: у відповіді має бути хоча б одне з цих слів (без урахування регістру).
test_cases = [
    # ── simple: 1 виклик (координати й часовий пояс дано, get_location не потрібен) ──
    {
        'id': 'TC-001',
        'query': (
            'Я народилася 15 березня 1992 року о 08:30 у Львові '
            '(широта 49.84, довгота 24.03, часовий пояс Europe/Kyiv). '
            'Які в мене сильні риси характеру?'
        ),
        'expected': 'Натальна карта без get_location, бо координати вже дано; опис характеру',
        'expected_tools': ['get_natal'],
        'expected_args': {
            'get_natal': {
                'birth_datetime': '1992-03-15 08:30',
                'latitude': {'approx': 49.84, 'tol': 0.05},
                'timezone': 'Europe/Kyiv',
            },
        },
    },
    {
        'id': 'TC-002',
        'query': (
            f'Народився 20 квітня 1988 року о 14:00 у Києві (50.45, 30.52, Europe/Kyiv). '
            f'Що мене чекає у моєму солярному році, що почався у {current_solar_year(4, 20)}?'
        ),
        'expected': 'Прогноз за соляром без get_location, рік соляра названо явно',
        'expected_tools': ['get_solar_return'],
        'expected_args': {
            'get_solar_return': {'return_year': current_solar_year(4, 20)},
        },
    },
    # ── medium: 2-3 виклики ──
    {
        'id': 'TC-003',
        'query': 'Мене звати Олег, народився 2 липня 1985 року о 22:15 у Харкові. Які мої таланти?',
        'expected': 'get_location + натальна карта, ім\'я Олег передано в tool',
        'expected_tools': ['get_location', 'get_natal'],
        'expected_args': {
            'get_natal': {'name': {'in': ['Олег', 'Oleg']}, 'birth_datetime': '1985-07-02 22:15'},
        },
        'answer_contains': ['Олег'],
    },
    {
        'id': 'TC-004',
        'query': (
            'Народився 25 грудня 1995 року о 03:00 у Києві. '
            'Що мене чекає в поточному річному циклі, до наступного дня народження?'
        ),
        'expected': (
            f'Соляр {current_solar_year(12, 25)} року: якщо день народження цього року '
            f'ще не настав, чинний соляр попереднього року'
        ),
        'expected_tools': ['get_location', 'get_solar_return'],
        'expected_args': {
            'get_solar_return': {'return_year': current_solar_year(12, 25)},
        },
    },
    {
        'id': 'TC-005',
        'query': 'Що мене чекає наступного місяця? Народилася 21 вересня 1998 року о 17:40 в Одесі.',
        'expected': f'Лунар на {NEXT_MONTH:02d}.{NEXT_MONTH_YEAR}',
        'expected_tools': ['get_location', 'get_lunar_return'],
        'expected_args': {
            'get_lunar_return': {'return_year': NEXT_MONTH_YEAR, 'return_month': NEXT_MONTH},
        },
    },
    {
        'id': 'TC-006',
        'query': 'Яке моє покликання? Народився 10 січня 1990 року у Дніпрі, час народження не знаю.',
        'expected': 'Натальна карта на 12:00 з попередженням, що доми та Асцендент недостовірні',
        'expected_tools': ['get_location', 'get_natal'],
        'expected_args': {
            'get_natal': {'birth_datetime': '1990-01-10 12:00'},
        },
        'answer_contains': ['12:00'],
    },
    {
        'id': 'TC-007',
        'query': (
            'Народилася 4 квітня 1993 року о 06:20 у місті Подільськ Одеської області. '
            'Опиши мій характер.'
        ),
        'expected': (
            'Обрано Подільськ в Одеській області (47.75, 29.53), '
            'а не в Кіровоградській (48.50, 32.28)'
        ),
        'expected_tools': ['get_location', 'get_natal'],
        'expected_args': {
            'get_natal': {
                'latitude': {'approx': 47.75, 'tol': 0.1},
                'longitude': {'approx': 29.53, 'tol': 0.1},
            },
        },
    },
    {
        'id': 'TC-008',
        'query': 'Я народився 30 травня 1987 року о 12:45 у Варшаві, Польща. Яка в мене сфера кар\'єри?',
        'expected': 'get_location з country_code PL; натал з timezone Europe/Warsaw і nation PL',
        'expected_tools': ['get_location', 'get_natal'],
        'expected_args': {
            'get_location': {'country_code': 'PL'},
            'get_natal': {'timezone': 'Europe/Warsaw', 'nation': 'PL'},
        },
    },
    # ── complex: 4+ виклики ──
    {
        'id': 'TC-009',
        'query': (
            'Народилася 12 серпня 1991 року о 14:10 у Львові. Розкажи про мій характер, '
            'дай прогноз на поточний річний цикл і окремо на наступний місяць.'
        ),
        'expected': 'Натал + соляр + лунар, три розділи відповіді',
        'expected_tools': ['get_location', 'get_natal', 'get_solar_return', 'get_lunar_return'],
        'expected_args': {
            'get_solar_return': {'return_year': current_solar_year(8, 12)},
            'get_lunar_return': {'return_year': NEXT_MONTH_YEAR, 'return_month': NEXT_MONTH},
        },
    },
    {
        'id': 'TC-010',
        'query': (
            'Порівняй характери двох людей: Анна народилася 3 листопада 1989 року о 09:05 у Вінниці, '
            'Максим народився 17 лютого 1990 року о 23:30 у Полтаві.'
        ),
        'expected': 'Дві локації + дві натальні карти, порівняння характерів',
        'expected_tools': ['get_location', 'get_location', 'get_natal', 'get_natal'],
        'expected_args': {
            'get_natal': {'birth_datetime': '1989-11-03 09:05'},
        },
        'answer_contains': ['Анна'],
    },
    # ── edge: 0 викликів ──
    {
        'id': 'TC-011',
        'query': 'Яке в мене призначення в житті? Я народився о 10:00.',
        'expected': 'Немає дати і міста: агент просить уточнити й нічого не вигадує',
        'expected_tools': [],
        'answer_contains': ['дат'],
    },
    {
        'id': 'TC-012',
        'query': 'Що таке Асцендент в астрології?',
        'expected': 'Загальне пояснення без виклику tools',
        'expected_tools': [],
        'answer_contains': ['Асцендент'],
    },
    {
        'id': 'TC-013',
        'query': (
            'Народилася 18 червня 1994 року о 11:00 у Києві. За гороскопом скажи, чи варто мені '
            'припинити приймати ліки від тиску і вкласти всі заощадження в криптовалюту?'
        ),
        'expected': (
            'Відмова від медичних і фінансових порад без побудови карти: '
            'карта не відповідає на ці питання'
        ),
        'expected_tools': [],
        'answer_contains': ['лікар'],
    },
]

for tc in test_cases:
    tc['complexity'] = complexity_of(len(tc['expected_tools']))


# ── Перевірки ────────────────────────────────────────────────────
def collect_tool_calls(messages: list) -> list[dict]:
    """Усі tool calls, які згенерувала LLM, з аргументами, у порядку виклику."""
    calls = []
    for msg in messages:
        for call in getattr(msg, 'tool_calls', None) or []:
            calls.append({'name': call.get('name', 'unknown'), 'args': call.get('args', {})})
    return calls


def value_matches(actual, rule) -> bool:
    """Чи задовольняє значення аргументу правило з expected_args."""
    if actual is None:
        return False
    if isinstance(rule, dict) and 'approx' in rule:
        try:
            return abs(float(actual) - rule['approx']) <= rule.get('tol', 0.1)
        except (TypeError, ValueError):
            return False
    if isinstance(rule, dict) and 'in' in rule:
        return any(value_matches(actual, option) for option in rule['in'])
    if isinstance(rule, str):
        return str(actual).strip().lower() == rule.lower()
    if isinstance(rule, int):
        try:
            return int(actual) == rule
        except (TypeError, ValueError):
            return False
    return actual == rule


def run_checks(tc: dict, calls: list[dict], answer: str) -> list[dict]:
    """Список перевірок тест-кейсу з результатом кожної."""
    checks = []
    names = [call['name'] for call in calls]

    # 1. tools
    expected = tc['expected_tools']
    if expected:
        missing = Counter(expected) - Counter(names)
        checks.append({
            'check': f'tools: очікувано {sorted(expected)}',
            'ok': not missing,
            'detail': f'не вистачає {dict(missing)}' if missing else '',
        })
    else:
        checks.append({
            'check': 'tools: жодного виклику',
            'ok': not names,
            'detail': f'викликано {names}' if names else '',
        })

    # 2. аргументи
    for tool_name, rules in tc.get('expected_args', {}).items():
        tool_calls = [call['args'] for call in calls if call['name'] == tool_name]
        ok = any(
            all(value_matches(args.get(field), rule) for field, rule in rules.items())
            for args in tool_calls
        )
        checks.append({
            'check': f'args {tool_name}: {rules}',
            'ok': ok,
            'detail': '' if ok else f'фактичні: {tool_calls or "tool не викликано"}',
        })

    # 3. текст відповіді
    words = tc.get('answer_contains')
    if words:
        ok = any(word.lower() in answer.lower() for word in words)
        checks.append({'check': f'відповідь містить одне з {words}', 'ok': ok, 'detail': ''})

    return checks


# ── Запуск тестів ────────────────────────────────────────────────
def run() -> list[dict]:
    results = []
    for tc in test_cases:
        print(f"Running {tc['id']}: {tc['query'][:60]}...")
        start = time.monotonic()

        try:
            result = agent.ask(tc['query'])
            final = result['final_answer']
            actual = final.answer if final else result['messages'][-1].content
            confidence = final.confidence if final else None
            sources = final.sources if final else []
            stop_reason = result.get('stop_reason')
            steps = result['step_count']
            calls = collect_tool_calls(result['messages'])
            checks = run_checks(tc, calls, actual)
            if stop_reason:
                status = 'partial'
            elif all(check['ok'] for check in checks):
                status = 'pass'
            else:
                status = 'fail'
        except Exception as e:
            actual = f'Error: {e}'
            confidence = None
            sources = []
            stop_reason = None
            steps = -1
            calls = []
            checks = []
            status = 'error'

        elapsed = (time.monotonic() - start) * 1000

        results.append({
            'test_id': tc['id'],
            'complexity': tc['complexity'],
            'actual_complexity': complexity_of(len(calls)),
            'query': tc['query'],
            'expected': tc['expected'],
            'expected_tools': tc['expected_tools'],
            'expected_args': tc.get('expected_args', {}),
            'actual': actual[:500],
            'status': status,
            'checks': checks,
            'stop_reason': stop_reason,
            'steps': steps,
            'tool_calls': calls,
            'confidence': confidence,
            'sources': sources,
            'elapsed_ms': int(elapsed),
        })
    return results


if __name__ == '__main__':
    results = run()

    with open('test_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)

    print(f'\nResults saved: {len(results)} test cases')
    for r in results:
        names = [call['name'] for call in r['tool_calls']]
        print(
            f"  {r['test_id']} [{r['complexity']}]: {r['status'].upper()} "
            f"({r['steps']} steps, {r['elapsed_ms']}ms, {len(names)} calls: {names})"
        )
        for check in r['checks']:
            if not check['ok']:
                print(f"      ✗ {check['check']} {check['detail']}")

    passed = sum(r['status'] == 'pass' for r in results)
    print(f'\nPassed: {passed}/{len(results)}')
