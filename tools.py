"""Інструменти астрологічного агента (Завдання 1).

Три tools: натальна карта, соляр, лунар.
LLM та граф тут немає: вони живуть в agent.py.
"""

import json as jsonlib
import os
from datetime import datetime as DateTime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

load_dotenv()

# ── Налаштування API ─────────────────────────────────────────────
BASE_URL = 'https://astrologer.p.rapidapi.com/api/v6'
RAPIDAPI_HOST = 'astrologer.p.rapidapi.com'
PATH_NATAL = 'context/birth-chart'
PATH_SOLAR_RETURN = 'context/solar-return'
PATH_LUNAR_RETURN = 'context/lunar-return'
REQUEST_TIMEOUT_SECONDS = 30

BIRTH_FORMAT = '%Y-%m-%d %H:%M'
MIN_YEAR = 1900
MAX_YEAR = 2100


# ── Pydantic-схеми ───────────────────────────────────────────────
class BirthData(BaseModel):
    """Дані народження: спільна основа для всіх трьох tools."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(description='Ім\'я особи (наприклад, "John Doe")')
    city: str = Field(description='Місто народження (наприклад, "Kyiv")')
    birth_datetime: DateTime = Field(
        description='Дата і час народження у форматі YYYY-MM-DD HH:MM '
                    '(наприклад, "1990-12-07 03:00")'
    )
    latitude: float = Field(description='Широта місця народження, від -90 до 90 (Київ: 50.4501)')
    longitude: float = Field(description='Довгота місця народження, від -180 до 180 (Київ: 30.5234)')
    timezone: str = Field(description='Часовий пояс IANA місця народження (наприклад, "Europe/Kyiv")')

    @field_validator('name', 'city')
    @classmethod
    def text_not_empty(cls, value: str) -> str:
        if len(value) < 2:
            raise ValueError('Значення повинно містити мінімум 2 символи')
        return value

    @field_validator('birth_datetime', mode='before')
    @classmethod
    def parse_birth_datetime(cls, value: str | DateTime) -> DateTime:
        if isinstance(value, DateTime):
            return value
        try:
            return DateTime.strptime(str(value).strip(), BIRTH_FORMAT)
        except ValueError:
            raise ValueError('Невірний формат дати. Використовуйте YYYY-MM-DD HH:MM')

    @field_validator('birth_datetime')
    @classmethod
    def birth_in_range(cls, value: DateTime) -> DateTime:
        if value.year < MIN_YEAR:
            raise ValueError(f'Рік народження не може бути раніше {MIN_YEAR}')
        if value > DateTime.now():
            raise ValueError('Дата народження не може бути в майбутньому')
        return value

    @field_validator('latitude')
    @classmethod
    def latitude_range(cls, value: float) -> float:
        if not -90 <= value <= 90:
            raise ValueError('Широта повинна бути в межах від -90 до 90')
        return value

    @field_validator('longitude')
    @classmethod
    def longitude_range(cls, value: float) -> float:
        if not -180 <= value <= 180:
            raise ValueError('Довгота повинна бути в межах від -180 до 180')
        return value

    @field_validator('timezone')
    @classmethod
    def timezone_exists(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError(f'Невідомий часовий пояс "{value}". Приклад: "Europe/Kyiv"')
        return value


class NatalInput(BirthData):
    """Параметри натальної карти: лише дані народження."""


class SolarReturnInput(BirthData):
    """Параметри соляра: дані народження та рік повернення."""

    return_year: int | None = Field(
        default=None,
        description='Рік, на який рахується соляр (наприклад, 2026). '
                    'Якщо не вказано, береться поточний рік',
    )

    @field_validator('return_year')
    @classmethod
    def return_year_range(cls, value: int | None) -> int | None:
        if value is not None and not MIN_YEAR <= value <= MAX_YEAR:
            raise ValueError(f'Рік повинен бути в межах від {MIN_YEAR} до {MAX_YEAR}')
        return value

    @model_validator(mode='after')
    def return_not_before_birth(self) -> 'SolarReturnInput':
        if self.return_year is not None and self.return_year < self.birth_datetime.year:
            raise ValueError('Рік соляра не може бути раніше року народження')
        return self


class LunarReturnInput(BirthData):
    """Параметри лунара: дані народження, рік та місяць повернення."""

    return_year: int | None = Field(
        default=None,
        description='Рік лунара (наприклад, 2026). Якщо не вказано, береться поточний рік',
    )
    return_month: int | None = Field(
        default=None,
        description='Місяць лунара, від 1 до 12. Якщо не вказано, береться поточний місяць',
    )

    @field_validator('return_year')
    @classmethod
    def return_year_range(cls, value: int | None) -> int | None:
        if value is not None and not MIN_YEAR <= value <= MAX_YEAR:
            raise ValueError(f'Рік повинен бути в межах від {MIN_YEAR} до {MAX_YEAR}')
        return value

    @field_validator('return_month')
    @classmethod
    def return_month_range(cls, value: int | None) -> int | None:
        if value is not None and not 1 <= value <= 12:
            raise ValueError('Місяць повинен бути в межах від 1 до 12')
        return value

    @model_validator(mode='after')
    def return_not_before_birth(self) -> 'LunarReturnInput':
        if self.return_year is not None and self.return_year < self.birth_datetime.year:
            raise ValueError('Рік лунара не може бути раніше року народження')
        return self


# ── Робота з API ─────────────────────────────────────────────────
class AstroApiError(Exception):
    """Помилка звернення до астрологічного API."""


def build_subject(name: str, city: str, birth_datetime: DateTime,
                  latitude: float, longitude: float, timezone: str) -> dict:
    """Зібрати блок subject для тіла запиту."""
    return {
        'name': name,
        'year': birth_datetime.year,
        'month': birth_datetime.month,
        'day': birth_datetime.day,
        'hour': birth_datetime.hour,
        'minute': birth_datetime.minute,
        'city': city,
        'longitude': longitude,
        'latitude': latitude,
        'timezone': timezone,
    }


def make_request(path: str, payload: dict) -> dict:
    """Виконати POST-запит до API та повернути JSON або кинути AstroApiError."""
    api_key = os.getenv('RAPIDAPI_KEY')
    if not api_key:
        raise AstroApiError('Не задано RAPIDAPI_KEY')

    headers = {
        'X-RapidAPI-Key': api_key,
        'X-RapidAPI-Host': RAPIDAPI_HOST,
        'Content-Type': 'application/json',
    }

    try:
        response = requests.post(
            f'{BASE_URL}/{path}', headers=headers, json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as error:
        raise AstroApiError(f'Запит не виконано: {error}')

    if not response.ok:
        raise AstroApiError(f'API повернув {response.status_code}: {response.text[:300]}')

    try:
        return response.json()
    except ValueError:
        raise AstroApiError('API повернув не JSON')


def call_api(path: str, payload: dict) -> str:
    """Викликати API та повернути рядок: дані карти або зрозумілий опис помилки.

    Помилку повертаємо текстом, а не винятком, щоб агент побачив її
    як Observation і міг відреагувати.
    """
    try:
        return jsonlib.dumps(make_request(path, payload), ensure_ascii=False)
    except AstroApiError as error:
        return f'ПОМИЛКА API: {error}'


# ── Tools ────────────────────────────────────────────────────────
@tool(args_schema=NatalInput)
def get_natal(name: str, city: str, birth_datetime: DateTime,
              latitude: float, longitude: float, timezone: str) -> str:
    """Отримати натальну карту: положення планет, домів та аспекти на момент народження.

    Використовуйте, коли питають про характер, сильні та слабкі сторони,
    таланти або про карту народження загалом. Від поточної дати не залежить.
    НЕ використовуйте для прогнозу на рік чи місяць.

    Приклад запиту: "Розкажи про мою натальну карту".

    Returns:
        JSON-рядок з описом натальної карти або рядок "ПОМИЛКА API: ...".
    """
    subject = build_subject(name, city, birth_datetime, latitude, longitude, timezone)
    return call_api(PATH_NATAL, {'subject': subject})


@tool(args_schema=SolarReturnInput)
def get_solar_return(name: str, city: str, birth_datetime: DateTime,
                     latitude: float, longitude: float, timezone: str,
                     return_year: int | None = None) -> str:
    """Отримати соляр: карту на момент повернення Сонця в натальне положення.

    Використовуйте для прогнозу на РІК (від дня народження до наступного).
    Соляр return_year починає діяти з дня народження в цьому році: якщо день
    народження ще не настав, чинним є соляр попереднього року.
    НЕ використовуйте для прогнозу на місяць.

    Приклад запиту: "Що мене чекає у 2026 році?".

    Returns:
        JSON-рядок з описом соляра або рядок "ПОМИЛКА API: ...".
    """
    subject = build_subject(name, city, birth_datetime, latitude, longitude, timezone)
    payload = {'subject': subject, 'year': return_year or DateTime.now().year}
    return call_api(PATH_SOLAR_RETURN, payload)


@tool(args_schema=LunarReturnInput)
def get_lunar_return(name: str, city: str, birth_datetime: DateTime,
                     latitude: float, longitude: float, timezone: str,
                     return_year: int | None = None,
                     return_month: int | None = None) -> str:
    """Отримати лунар: карту на момент повернення Місяця в натальне положення.

    Використовуйте для прогнозу на МІСЯЦЬ (лунар діє близько 27 днів).
    Повертається перший лунар, що починається у вказаному місяці.
    НЕ використовуйте для прогнозу на рік.

    Приклад запиту: "Який у мене буде грудень?".

    Returns:
        JSON-рядок з описом лунара або рядок "ПОМИЛКА API: ...".
    """
    now = DateTime.now()
    subject = build_subject(name, city, birth_datetime, latitude, longitude, timezone)
    payload = {
        'subject': subject,
        'year': return_year or now.year,
        # УВАГА: поле month я не перевіряла, звір з документацією своєї версії API
        'month': return_month or now.month,
    }
    return call_api(PATH_LUNAR_RETURN, payload)


ASTRO_TOOLS = [get_natal, get_solar_return, get_lunar_return]


# ── Демонстрація та unit-тести ───────────────────────────────────
VALID_BIRTH = {
    'name': 'John Doe',
    'city': 'Kyiv',
    'birth_datetime': '1990-12-07 03:00',
    'latitude': 50.45,
    'longitude': 30.52,
    'timezone': 'Europe/Kyiv',
}


def expect_invalid(schema: type[BaseModel], label: str, **overrides) -> None:
    """Перевірити, що схема відхиляє некоректні дані."""
    try:
        schema(**{**VALID_BIRTH, **overrides})
    except ValueError as error:
        message = error.errors()[0]['msg']
        print(f'  OK   {schema.__name__}: {label} -> {message}')
    else:
        raise AssertionError(f'{schema.__name__}: {label} мало бути відхилено')


def run_validation_tests() -> None:
    """Unit-тести схем: коректні дані проходять, некоректні відхиляються."""
    print('Валідація:')
    for schema in (NatalInput, SolarReturnInput, LunarReturnInput):
        schema(**VALID_BIRTH)
        print(f'  OK   {schema.__name__}: коректні дані прийнято')

    expect_invalid(NatalInput, 'порожнє місто', city='')
    expect_invalid(NatalInput, 'дата не у форматі', birth_datetime='07.12.1990')
    expect_invalid(NatalInput, 'дата в майбутньому', birth_datetime='2990-01-01 00:00')
    expect_invalid(NatalInput, 'широта 120', latitude=120)
    expect_invalid(NatalInput, 'довгота -200', longitude=-200)
    expect_invalid(NatalInput, 'неіснуючий пояс', timezone='Europe/Nowhere')
    expect_invalid(SolarReturnInput, 'рік до народження', return_year=1980)
    expect_invalid(SolarReturnInput, 'рік 3000', return_year=3000)
    expect_invalid(LunarReturnInput, 'місяць 13', return_month=13)
    expect_invalid(LunarReturnInput, 'рік до народження', return_year=1980)


def run_tool_demo() -> None:
    """Окремий виклик кожного tool. Потребує RAPIDAPI_KEY."""
    print('Виклики tools:')
    calls = [
        (get_natal, VALID_BIRTH),
        (get_solar_return, {**VALID_BIRTH, 'return_year': 2026}),
        (get_lunar_return, {**VALID_BIRTH, 'return_year': 2026, 'return_month': 12}),
    ]
    for astro_tool, arguments in calls:
        result = astro_tool.invoke(arguments)
        print(f'  {astro_tool.name}: {result[:300]}')


if __name__ == '__main__':
    run_validation_tests()
    run_tool_demo()