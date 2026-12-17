"""Seeded synthetic catalog, users, and clickstream-style interactions.

All data in this module is generated locally from templates and a fixed
random seed. No employer, customer, or third-party data is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# category -> (title phrase, descriptive tags, price range in USD)
CATEGORIES: dict[str, tuple[str, str, tuple[float, float]]] = {
    "running-shoes": (
        "Running Shoes",
        "lightweight breathable marathon training cushioning",
        (60.0, 220.0),
    ),
    "headphones": (
        "Wireless Noise Cancelling Headphones",
        "bluetooth over ear audio battery microphone",
        (40.0, 350.0),
    ),
    "laptops": (
        "Ultra Thin Laptop",
        "notebook ssd memory processor aluminium portable",
        (500.0, 2200.0),
    ),
    "yoga": (
        "Non Slip Yoga Mat",
        "exercise fitness stretching grip cushion",
        (20.0, 120.0),
    ),
    "coffee": (
        "Espresso Coffee Maker",
        "brewing kitchen steam milk frother beans",
        (80.0, 700.0),
    ),
    "backpacks": (
        "Water Resistant Travel Backpack",
        "hiking laptop compartment durable straps",
        (35.0, 250.0),
    ),
    "smartwatches": (
        "Fitness Smart Watch",
        "heart rate gps sleep tracking notifications",
        (70.0, 450.0),
    ),
    "skincare": (
        "Vitamin C Face Serum",
        "skin glow hydration dermatologist daily routine",
        (15.0, 110.0),
    ),
}

BRANDS = [
    "NorthPeak", "UrbanFit", "TechNova", "AquaPure",
    "EcoLiving", "ProSound", "FlexCore", "BrightHome",
]
COLORS = ["black", "white", "blue", "grey", "green", "red"]

ACTION_WEIGHTS = {"view": 1.0, "click": 2.0, "purchase": 4.0}


@dataclass(frozen=True)
class Product:
    product_id: str
    title: str
    category: str
    brand: str
    price: float
    rating: float
    popularity: float  # synthetic prior in [0, 1]
    tags: str

    @property
    def document(self) -> str:
        return f"{self.title} {self.category.replace('-', ' ')} {self.brand} {self.tags}"

    def to_dict(self) -> dict:
        return {
            "product_id": self.product_id,
            "title": self.title,
            "category": self.category,
            "brand": self.brand,
            "price": round(self.price, 2),
            "rating": round(self.rating, 2),
        }


@dataclass
class Dataset:
    products: list[Product]
    user_ids: list[str]
    # user_id -> {product_id: summed interaction weight}
    interactions: dict[str, dict[str, float]] = field(default_factory=dict)
    # user_id -> preferred categories (synthetic ground truth, for cold start)
    user_preferences: dict[str, list[str]] = field(default_factory=dict)

    @property
    def product_index(self) -> dict[str, Product]:
        return {p.product_id: p for p in self.products}


def generate_catalog(rng: np.random.Generator, per_category: int = 30) -> list[Product]:
    products: list[Product] = []
    for category, (phrase, tags, (lo, hi)) in CATEGORIES.items():
        for i in range(per_category):
            brand = BRANDS[(i + len(products)) % len(BRANDS)]
            color = COLORS[i % len(COLORS)]
            products.append(
                Product(
                    product_id=f"prod_{len(products):04d}",
                    title=f"{brand} {phrase} {color} model {i + 1}",
                    category=category,
                    brand=brand,
                    price=float(rng.uniform(lo, hi)),
                    rating=float(np.clip(rng.normal(4.2, 0.35), 3.0, 5.0)),
                    popularity=float(rng.beta(2.0, 5.0)),
                    tags=tags,
                )
            )
    return products


def generate_dataset(
    seed: int = 42,
    n_users: int = 400,
    per_category: int = 30,
    interactions_per_user: int = 25,
) -> Dataset:
    """Generate a fully synthetic, reproducible dataset."""
    rng = np.random.default_rng(seed)
    products = generate_catalog(rng, per_category=per_category)
    categories = list(CATEGORIES)
    by_category: dict[str, list[Product]] = {c: [] for c in categories}
    for product in products:
        by_category[product.category].append(product)

    user_ids: list[str] = []
    interactions: dict[str, dict[str, float]] = {}
    preferences: dict[str, list[str]] = {}

    for u in range(n_users):
        user_id = f"user_{u:04d}"
        user_ids.append(user_id)
        preferred = list(rng.choice(categories, size=2, replace=False))
        preferences[user_id] = preferred

        # Affinity: preferred categories dominate, everything else is rare.
        affinity = np.array(
            [0.42 if c in preferred else 0.16 / (len(categories) - 2) for c in categories]
        )
        affinity = affinity / affinity.sum()

        history: dict[str, float] = {}
        for _ in range(interactions_per_user):
            category = str(rng.choice(categories, p=affinity))
            pool = by_category[category]
            weights = np.array([0.2 + p.popularity for p in pool])
            product = pool[int(rng.choice(len(pool), p=weights / weights.sum()))]
            action = str(rng.choice(
                ["view", "click", "purchase"], p=[0.55, 0.30, 0.15]
            ))
            history[product.product_id] = (
                history.get(product.product_id, 0.0) + ACTION_WEIGHTS[action]
            )
        interactions[user_id] = history

    return Dataset(
        products=products,
        user_ids=user_ids,
        interactions=interactions,
        user_preferences=preferences,
    )


def train_test_split(
    dataset: Dataset, seed: int = 42, test_fraction: float = 0.2
) -> tuple[dict[str, dict[str, float]], dict[str, set[str]]]:
    """Hold out a seeded fraction of each user's items as relevance ground truth."""
    rng = np.random.default_rng(seed + 1)
    train: dict[str, dict[str, float]] = {}
    test: dict[str, set[str]] = {}
    for user_id, history in dataset.interactions.items():
        items = list(history)
        rng.shuffle(items)
        n_test = max(1, int(round(len(items) * test_fraction)))
        test_items = items[:n_test]
        test[user_id] = set(test_items)
        train[user_id] = {pid: history[pid] for pid in items[n_test:]}
    return train, test
