"""Pydantic schemas. `extra="forbid"` makes an invented field a validation error instead of a silent drop."""
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------- reviews
class Overall(str, Enum):
    positive = "positive"
    negative = "negative"
    mixed = "mixed"
    neutral = "neutral"


class AspectSentiment(str, Enum):
    positive = "positive"
    negative = "negative"
    neutral = "neutral"


class Aspect(str, Enum):
    food = "food"
    service = "service"
    price = "price"
    ambience = "ambience"
    cleanliness = "cleanliness"
    location = "location"
    acting = "acting"
    plot = "plot"
    directing = "directing"
    visuals = "visuals"
    music = "music"
    pacing = "pacing"


class AspectOpinion(StrictModel):
    aspect: Aspect
    sentiment: AspectSentiment


class ReviewExtraction(StrictModel):
    overall: Overall
    aspects: list[AspectOpinion] = Field(description="One entry per aspect the review judges; may be empty")


# --------------------------------------------------------------- expense rules
class Category(str, Enum):
    meals = "meals"
    lodging = "lodging"
    flights = "flights"
    ground_transport = "ground_transport"
    software = "software"
    office_supplies = "office_supplies"
    training = "training"
    entertainment = "entertainment"
    any = "any"


class Condition(str, Enum):
    over = "over"          # amount >  threshold
    at_least = "at_least"  # amount >= threshold
    under = "under"        # amount <  threshold
    up_to = "up_to"        # amount <= threshold
    always = "always"      # no threshold


class Currency(str, Enum):
    EUR = "EUR"
    USD = "USD"
    GBP = "GBP"
    CHF = "CHF"


class Approver(str, Enum):
    auto = "auto"  # no approval needed
    manager = "manager"
    finance = "finance"
    director = "director"


class ExpenseRule(StrictModel):
    category: Category
    condition: Condition
    threshold: float | None = Field(description="Amount as a number; null when condition is 'always'")
    currency: Currency | None = Field(description="null when the text names no currency")
    approver: Approver | None = Field(description="null when approval is required but the text does not say by whom")


class RuleExtraction(StrictModel):
    """A list, because one sentence can state several rules, or none."""
    rules: list[ExpenseRule]
