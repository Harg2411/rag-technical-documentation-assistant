# Pydantic Documentation

## Introduction

Pydantic is the most widely used data validation library for Python. It enforces type hints at runtime and provides user-friendly errors when data is invalid. It is used extensively by FastAPI.

## Installation

```bash
pip install pydantic
```

## Basic Models

```python
from pydantic import BaseModel

class User(BaseModel):
    id: int
    name: str = "John Doe"
    signup_ts: datetime | None = None
    friends: list[int] = []

user = User(id="123", signup_ts="2019-06-01 12:22", friends=[1, 2, "3"])
print(user.id)       # 123
print(user.name)     # John Doe
```

## Field Validation

Use `Field` for additional validation constraints:

```python
from pydantic import BaseModel, Field

class Item(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    price: float = Field(gt=0, description="Price must be positive")
    quantity: int = Field(default=1, ge=1, le=1000)
```

## Validators

Use `@field_validator` for custom validation logic:

```python
from pydantic import BaseModel, field_validator

class UserModel(BaseModel):
    username: str

    @field_validator("username")
    @classmethod
    def username_alphanumeric(cls, v: str) -> str:
        assert v.isalnum(), "must be alphanumeric"
        return v
```

## Model Validators

For cross-field validation use `@model_validator`:

```python
from pydantic import BaseModel, model_validator

class UserModel(BaseModel):
    username: str
    password: str
    confirm_password: str

    @model_validator(mode="after")
    def passwords_match(self) -> "UserModel":
        if self.password != self.confirm_password:
            raise ValueError("Passwords do not match")
        return self
```

## Nested Models

Pydantic models can be nested:

```python
class Address(BaseModel):
    street: str
    city: str
    country: str = "US"

class Person(BaseModel):
    name: str
    address: Address

person = Person(name="John", address={"street": "123 Main St", "city": "NYC"})
```

## TypedDict and Dataclasses

Pydantic can also validate TypedDict and dataclasses:

```python
from typing import TypedDict
from pydantic import TypeAdapter

class Point(TypedDict):
    x: int
    y: int

adapter = TypeAdapter(Point)
adapter.validate_python({"x": 1, "y": 2})  # OK
adapter.validate_python({"x": "not int", "y": 2})  # ValidationError
```

## Serialization

Convert models to dicts and JSON:

```python
user = User(id=123, name="Alice")
user.model_dump()           # {"id": 123, "name": "Alice", ...}
user.model_dump_json()      # '{"id":123,"name":"Alice",...}'

# Exclude None values
user.model_dump(exclude_none=True)

# Include only certain fields
user.model_dump(include={"id", "name"})
```

## Settings Management

Pydantic Settings for environment variable configuration:

```python
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    database_url: str
    api_key: str
    debug: bool = False

    class Config:
        env_file = ".env"

settings = Settings()
```

## Schema Generation

Generate JSON Schema from models:

```python
print(User.model_json_schema())
# {"title": "User", "type": "object", "properties": {...}}
```

## Error Handling

Pydantic raises `ValidationError` on invalid data:

```python
from pydantic import ValidationError

try:
    User(id="not_an_int")
except ValidationError as e:
    print(e.errors())
    # [{"loc": ("id",), "msg": "value is not a valid integer", ...}]
```

## Computed Fields

Use `@computed_field` for derived fields:

```python
from pydantic import BaseModel, computed_field

class Rectangle(BaseModel):
    width: float
    height: float

    @computed_field
    @property
    def area(self) -> float:
        return self.width * self.height
```

## Generic Models

```python
from typing import Generic, TypeVar
from pydantic import BaseModel

T = TypeVar("T")

class Response(BaseModel, Generic[T]):
    data: T
    error: str | None = None

resp = Response[int](data=42)
```

## Integration with FastAPI

FastAPI uses Pydantic for request/response validation automatically. Any Pydantic model used as a type hint in a path function becomes the expected request body schema and is reflected in the auto-generated OpenAPI docs.

## Performance

Pydantic v2 is written in Rust and is 5-50x faster than v1 for most use cases. Use `model_config = ConfigDict(strict=True)` for strict mode validation.
