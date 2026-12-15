"""Offline evaluation dataset: generation, stratified splits and leakage checks.

Every item carries its prompt, a reference answer and enough metadata to grade a
model's reply without a human in the loop. Five categories are covered, each at
three difficulty levels:

    math            arithmetic and multi-step word problems      graded as a number
    extraction      pull fields out of order messages            graded as JSON
    classification  route a customer-support ticket              graded as a label
    factual_qa      short general-knowledge questions            graded against aliases
    reasoning       weekday arithmetic and ordering puzzles      graded as a label

Generated items are deterministic for a given seed, so the dataset can be rebuilt
exactly from the code.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

CATEGORIES = ["math", "extraction", "classification", "factual_qa", "reasoning"]
DIFFICULTIES = ["easy", "medium", "hard"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
TICKET_LABELS = ["billing", "delivery", "technical", "account"]


@dataclass
class Item:
    id: str
    category: str
    difficulty: str
    prompt: str
    answer_type: str                 # number | json | label | text
    reference: Any                   # number, dict, label string, or list of accepted aliases
    labels: list[str] = field(default_factory=list)       # allowed answers for label items
    tolerance: float = 0.0           # for numbers
    distractors: list[str] = field(default_factory=list)  # plausible wrong answers (used by the simulator)
    split: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @staticmethod
    def from_dict(d: dict) -> "Item":
        return Item(**d)


# --------------------------------------------------------------------------- helpers

def _fmt_num(x: float) -> str:
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.2f}"


def normalise_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


# --------------------------------------------------------------------------- math

def _math_items(rng: random.Random, per_level: int) -> list[Item]:
    items: list[Item] = []

    def easy() -> Item:
        a, b = rng.randint(12, 99), rng.randint(12, 99)
        op = rng.choice(["+", "-", "*"])
        if op == "-" and b > a:
            a, b = b, a
        ans = {"+": a + b, "-": a - b, "*": a * b}[op]
        prompt = f"What is {a} {op} {b}? Answer with the number only."
        d = [ans + 1, ans - 10, ans + 10]
        return Item("", "math", "easy", prompt, "number", ans, tolerance=0.0, distractors=[_fmt_num(x) for x in d])

    def medium() -> Item:
        a = rng.randint(200, 900)
        b = rng.randint(10, 60)
        days = rng.randint(2, 7)
        c = rng.randint(20, 150)
        ans = a - b * days + c
        prompt = (f"A warehouse holds {a} boxes. It ships out {b} boxes every day for {days} days, "
                  f"and during that time it receives one delivery of {c} new boxes. "
                  f"How many boxes are in the warehouse at the end? Answer with the number only.")
        d = [a - b * days, a - b * days - c, a - b + c]
        return Item("", "math", "medium", prompt, "number", ans, distractors=[_fmt_num(x) for x in d])

    def hard() -> Item:
        p = rng.randint(50, 500)
        up = rng.choice([5, 8, 10, 12, 15, 20, 25, 30])
        down = rng.choice([5, 8, 10, 12, 15, 20, 25, 30])
        q = rng.randint(2, 9)
        ans = round(p * (1 + up / 100) * (1 - down / 100) * q, 2)
        prompt = (f"A product costs RM{p}. Its price rises by {up}% and the new price is then cut by {down}%. "
                  f"A customer buys {q} units at the final price. What do they pay in total, in RM, "
                  f"rounded to 2 decimal places? Answer with the number only.")
        d = [round(p * (1 + (up - down) / 100) * q, 2), round(p * (1 + up / 100) * (1 - down / 100), 2),
             round(p * (1 - down / 100) * q, 2)]
        return Item("", "math", "hard", prompt, "number", ans, tolerance=0.01, distractors=[_fmt_num(x) for x in d])

    for gen in (easy, medium, hard):
        items += _unique(gen, per_level)
    return items


# --------------------------------------------------------------------------- extraction

CUSTOMERS = ["Aisyah Rahman", "Budi Santoso", "Chen Wei Ling", "Dewi Lestari", "Farid Hakim", "Grace Tan",
             "Hafiz Ismail", "Indah Permata", "Jason Lim", "Kavitha Raj", "Lukas Wijaya", "Mei Ling Ong",
             "Nur Syafiqah", "Omar Siddiq", "Putri Ayu", "Rizky Pratama", "Siti Nurhaliza Amin", "Teo Jun Hao"]
PRODUCTS = ["instant noodles", "palm cooking oil", "jasmine rice", "chilli sauce", "sweet soy sauce",
            "coconut milk", "potato chips", "biscuit packs", "bottled tea", "frozen dumplings"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def _extraction_items(rng: random.Random, per_level: int) -> list[Item]:
    def order_id() -> str:
        return f"ORD-{rng.randint(10000, 99999)}"

    def easy() -> Item:
        oid, cust = order_id(), rng.choice(CUSTOMERS)
        prompt = (f'Order {oid} was placed by {cust}.\n\n'
                  f'Return only a JSON object with the keys "order_id" and "customer".')
        ref = {"order_id": oid, "customer": cust}
        wrong = {"order_id": oid, "customer": rng.choice([c for c in CUSTOMERS if c != cust])}
        return Item("", "extraction", "easy", prompt, "json", ref, distractors=[json.dumps(wrong)])

    def medium() -> Item:
        oid, cust, prod = order_id(), rng.choice(CUSTOMERS), rng.choice(PRODUCTS)
        qty = rng.randint(5, 400)
        day, month = rng.randint(1, 28), rng.choice(MONTHS)
        prompt = (f"On {day} {month}, {cust} ordered {qty} cartons of {prod} under order number {oid}.\n\n"
                  f'Return only a JSON object with the keys "order_id", "customer", "product" and "quantity" '
                  f"(quantity as a number).")
        ref = {"order_id": oid, "customer": cust, "product": prod, "quantity": qty}
        wrong = dict(ref, quantity=day)
        return Item("", "extraction", "medium", prompt, "json", ref, tolerance=0.0, distractors=[json.dumps(wrong)])

    def hard() -> Item:
        oid, cust, prod = order_id(), rng.choice(CUSTOMERS), rng.choice(PRODUCTS)
        ticket = rng.randint(1000, 9999)
        qty, old_qty = rng.randint(10, 250), rng.randint(10, 250)
        price = rng.choice([12.5, 18.9, 23.4, 31.0, 7.25, 45.8, 9.9, 15.75])
        month = rng.choice(MONTHS)
        total = round(qty * price, 2)
        prompt = (f"Hi team, following up on ticket #{ticket} from last week. {cust} has now confirmed order {oid} "
                  f"for {qty} cartons of {prod} at RM{price:.2f} per carton. For reference, they ordered "
                  f"{old_qty} cartons back in {month}, which has already been invoiced. Please invoice the new order.\n\n"
                  f'Return only a JSON object with the keys "order_id", "customer", "quantity" and "total" '
                  f"for the NEW order (quantity and total as numbers, total in RM).")
        ref = {"order_id": oid, "customer": cust, "quantity": qty, "total": total}
        wrong1 = dict(ref, quantity=old_qty, total=round(old_qty * price, 2))
        wrong2 = dict(ref, order_id=f"#{ticket}")
        return Item("", "extraction", "hard", prompt, "json", ref, tolerance=0.01,
                    distractors=[json.dumps(wrong1), json.dumps(wrong2)])

    items: list[Item] = []
    for gen in (easy, medium, hard):
        items += _unique(gen, per_level)
    return items


# --------------------------------------------------------------------------- classification

TICKET_EASY = {
    "billing": ["I was charged twice for my last order.", "Can I get a refund for the duplicate payment?",
                "My invoice shows the wrong amount.", "Why was my card charged before delivery?",
                "Please send me a receipt for my payment.", "The promo code discount was not applied to my bill."],
    "delivery": ["My parcel has not arrived yet.", "Where is my package?", "The courier delivered to the wrong address.",
                 "My order is stuck in transit.", "Can I change the delivery date?", "The box arrived damaged."],
    "technical": ["The app crashes when I open it.", "I can't load the checkout page.", "The website shows an error 500.",
                  "Push notifications are not working.", "The search bar returns nothing.", "The app freezes on the payment screen."],
    "account": ["I forgot my password.", "How do I change my email address?", "Please delete my account.",
                "I can't verify my phone number.", "My account was locked.", "How do I update my profile name?"],
}
TICKET_MEDIUM = {
    "billing": ["Looking at my bank statement, the same amount went out two times on Tuesday and I only bought one thing.",
                "The total I paid doesn't match what the cart said before I confirmed. I'd like the difference back.",
                "I cancelled within the allowed window but the money still hasn't come back to my card.",
                "Your system took the full price even though the voucher was accepted at checkout."],
    "delivery": ["It has been nine days since the order was confirmed and tracking hasn't moved since it left the hub.",
                 "The rider marked it as handed over but nobody at my house received anything.",
                 "Half of what I ordered came today, the rest is nowhere to be seen.",
                 "I'll be away next week, so can the parcel be held until I'm back?"],
    "technical": ["Every time I tap on my orders the screen goes white and I have to restart my phone.",
                  "After the latest update I'm stuck on the loading spinner and can't get past it.",
                  "The page keeps refreshing itself when I try to enter my card details.",
                  "Pictures of the products don't load on my laptop, only grey boxes."],
    "account": ["I changed phones and now the login code goes to my old number.",
                "Someone else seems to be using my login, there are orders I don't recognise in my history.",
                "I'd like everything about me removed from your records.",
                "The name on my profile is misspelled and the edit button is greyed out."],
}
TICKET_HARD_PRIMARY = {
    "billing": "what I really need sorted is that I was charged for both orders even though one was cancelled",
    "delivery": "my actual problem is that the replacement parcel still hasn't reached me after two weeks",
    "technical": "the main issue is that the app crashes every time I open the tracking page",
    "account": "what I need most is to get back into my profile, since the reset link never arrives",
}
TICKET_HARD_SECONDARY = {
    "billing": "the refund for last month took a while",
    "delivery": "the courier was a bit late last time",
    "technical": "the website was slow yesterday",
    "account": "I had to log in twice this morning",
}


def _classification_items(rng: random.Random, per_level: int) -> list[Item]:
    instruction = ("\n\nClassify this support ticket. Reply with exactly one word from: "
                   "billing, delivery, technical, account.")

    def make(diff: str) -> Item:
        label = rng.choice(TICKET_LABELS)
        others = [x for x in TICKET_LABELS if x != label]
        if diff == "easy":
            text = rng.choice(TICKET_EASY[label])
            prefix = rng.choice(["", "Hello, ", "Hi, ", "Good morning. "])
            keep_case = text.startswith(("I ", "I'"))
            text = prefix + (text[0].lower() + text[1:] if prefix and not keep_case else text)
        elif diff == "medium":
            text = rng.choice(TICKET_MEDIUM[label])
            name = rng.choice(CUSTOMERS).split()[0]
            text = f"Hi, this is {name}. {text}"
        else:
            sec = rng.choice(others)
            name = rng.choice(CUSTOMERS).split()[0]
            text = (f"Hi, {name} here. Honestly {TICKET_HARD_SECONDARY[sec]}, and I mentioned that before, "
                    f"but {TICKET_HARD_PRIMARY[label]}. Order {rng.randint(10000, 99999)}.")
            others = [sec] + [o for o in others if o != sec]
        return Item("", "classification", diff, f"Ticket: {text}{instruction}", "label", label,
                    labels=list(TICKET_LABELS), distractors=others[:2])

    items: list[Item] = []
    for diff in DIFFICULTIES:
        items += _unique(lambda d=diff: make(d), per_level)
    return items


# --------------------------------------------------------------------------- factual QA (hand-written)

# (question, accepted answers, plausible wrong answers)
FACTS = {
    "easy": [
        ("What is the capital city of Japan?", ["Tokyo"], ["Kyoto", "Osaka"]),
        ("What is the chemical symbol for gold?", ["Au"], ["Ag", "Go"]),
        ("Which planet is the largest in the Solar System?", ["Jupiter"], ["Saturn", "Neptune"]),
        ("At sea level, what is the boiling point of water in degrees Celsius?", ["100"], ["90", "212"]),
        ("Who wrote the play Romeo and Juliet?", ["William Shakespeare", "Shakespeare"], ["Charles Dickens", "Christopher Marlowe"]),
        ("How many days are there in a leap year?", ["366"], ["365", "364"]),
        ("Which ocean is the largest?", ["Pacific", "Pacific Ocean"], ["Atlantic", "Indian Ocean"]),
        ("What is the currency of Japan?", ["yen", "Japanese yen"], ["won", "yuan"]),
        ("How many sides does a hexagon have?", ["6", "six"], ["8", "5"]),
        ("Which planet is known as the Red Planet?", ["Mars"], ["Venus", "Mercury"]),
        ("What is the chemical formula of water?", ["H2O"], ["CO2", "H2O2"]),
        ("Who painted the Mona Lisa?", ["Leonardo da Vinci", "da Vinci", "Leonardo"], ["Michelangelo", "Raphael"]),
        ("What is the capital city of Malaysia?", ["Kuala Lumpur"], ["Putrajaya", "Penang"]),
        ("What gas do plants take in from the air for photosynthesis?", ["carbon dioxide", "CO2"], ["oxygen", "nitrogen"]),
        ("How many minutes are there in an hour?", ["60", "sixty"], ["100", "30"]),
    ],
    "medium": [
        ("What is the capital city of Australia?", ["Canberra"], ["Sydney", "Melbourne"]),
        ("What is the chemical symbol for sodium?", ["Na"], ["So", "S"]),
        ("In which year did the Berlin Wall fall?", ["1989"], ["1991", "1987"]),
        ("What is the longest river in Africa?", ["Nile", "the Nile", "Nile River"], ["Congo", "Niger"]),
        ("What is the smallest prime number?", ["2", "two"], ["1", "3"]),
        ("How many bones are in the adult human body?", ["206"], ["212", "201"]),
        ("What is the capital city of Canada?", ["Ottawa"], ["Toronto", "Montreal"]),
        ("Who developed the theory of general relativity?", ["Albert Einstein", "Einstein"], ["Isaac Newton", "Niels Bohr"]),
        ("What is the hardest naturally occurring mineral?", ["diamond"], ["quartz", "corundum"]),
        ("Which element has atomic number 1?", ["hydrogen"], ["helium", "oxygen"]),
        ("In which year did humans first land on the Moon?", ["1969"], ["1968", "1972"]),
        ("What is the capital city of Turkey?", ["Ankara"], ["Istanbul", "Izmir"]),
        ("What is the main official language of Brazil?", ["Portuguese"], ["Spanish", "Brazilian"]),
        ("What is the atomic number of carbon?", ["6", "six"], ["12", "8"]),
        ("Who wrote The Wealth of Nations?", ["Adam Smith"], ["John Maynard Keynes", "Karl Marx"]),
    ],
    "hard": [
        ("What is the chemical symbol for tungsten?", ["W"], ["Tu", "Tg"]),
        ("What is the capital city of Kazakhstan?", ["Astana"], ["Almaty", "Shymkent"]),
        ("In which year did the Federation of Malaya gain independence?", ["1957"], ["1963", "1965"]),
        ("Who wrote the novel One Hundred Years of Solitude?",
         ["Gabriel Garcia Marquez", "Gabriel García Márquez", "Garcia Marquez", "García Márquez", "Marquez"],
         ["Jorge Luis Borges", "Mario Vargas Llosa"]),
        ("What is the SI unit of electrical resistance?", ["ohm", "ohms"], ["volt", "ampere"]),
        ("What is the capital city of Myanmar?", ["Naypyidaw", "Nay Pyi Taw", "Naypyitaw"], ["Yangon", "Mandalay"]),
        ("In which year was the Peace of Westphalia signed?", ["1648"], ["1618", "1658"]),
        ("Which astronomer wrote De revolutionibus orbium coelestium?", ["Nicolaus Copernicus", "Copernicus"],
         ["Galileo Galilei", "Johannes Kepler"]),
        ("What is the name of the deepest known point in the Earth's oceans?",
         ["Challenger Deep", "Mariana Trench", "the Mariana Trench"], ["Tonga Trench", "Puerto Rico Trench"]),
        ("What is the chemical symbol for potassium?", ["K"], ["P", "Po"]),
        ("What is the capital city of Nigeria?", ["Abuja"], ["Lagos", "Ibadan"]),
        ("In which year was the Bretton Woods conference held?", ["1944"], ["1945", "1946"]),
        ("What is the highest mountain in Malaysia?", ["Mount Kinabalu", "Kinabalu", "Gunung Kinabalu"],
         ["Mount Tahan", "Gunung Mulu"]),
        ("Which mathematician proved the incompleteness theorems in 1931?", ["Kurt Godel", "Kurt Gödel", "Godel", "Gödel"],
         ["David Hilbert", "Alan Turing"]),
        ("Which Indonesian island is home to the city of Makassar?", ["Sulawesi", "Celebes"], ["Borneo", "Sumatra"]),
    ],
}


def _factual_items(per_level: int) -> list[Item]:
    items: list[Item] = []
    for diff in DIFFICULTIES:
        for q, aliases, wrong in FACTS[diff][:per_level]:
            items.append(Item("", "factual_qa", diff, f"{q} Answer with a short name, word or number only.",
                              "text", aliases, distractors=wrong))
    return items


# --------------------------------------------------------------------------- reasoning

NAMES = ["Ali", "Budi", "Chen", "Dewi", "Eka", "Farah", "Gita", "Hana", "Irfan", "Joko"]


def _reasoning_items(rng: random.Random, per_level: int) -> list[Item]:
    def weekday(diff: str) -> Item:
        start = rng.randrange(7)
        if diff == "easy":
            n = rng.randint(1, 6)
            ans = WEEKDAYS[(start + n) % 7]
            prompt = f"Today is {WEEKDAYS[start]}. What day of the week will it be in {n} days?"
            wrong = [WEEKDAYS[(start + n + 1) % 7], WEEKDAYS[(start + n - 1) % 7]]
        elif diff == "medium":
            n = rng.randint(9, 75)
            ans = WEEKDAYS[(start - n) % 7]
            prompt = f"Today is {WEEKDAYS[start]}. What day of the week was it {n} days ago?"
            wrong = [WEEKDAYS[(start + n) % 7], WEEKDAYS[(start - n + 1) % 7]]
        else:
            n = rng.randint(120, 900)
            target = WEEKDAYS[start]
            ans = WEEKDAYS[(start - n) % 7]
            prompt = (f"{n} days from today will be a {target}. What day of the week is it today?")
            wrong = [WEEKDAYS[(start + n) % 7], WEEKDAYS[(start - n + 1) % 7]]
        prompt += " Answer with the day only."
        return Item("", "reasoning", diff, prompt, "label", ans, labels=list(WEEKDAYS),
                    distractors=[w for w in wrong if w != ans])

    def ordering(diff: str) -> Item:
        k = {"easy": 3, "medium": 4, "hard": 5}[diff]
        people = rng.sample(NAMES, k)          # tallest -> shortest
        facts = [f"{people[i]} is taller than {people[i + 1]}." for i in range(k - 1)]
        if diff != "easy":
            rng.shuffle(facts)
        if diff == "hard":
            question = "Who is the second tallest?"
            ans = people[1]
        else:
            question = "Who is the shortest?"
            ans = people[-1]
        prompt = " ".join(facts) + f" {question} Answer with the name only."
        wrong = [p for p in people if p != ans][:2]
        return Item("", "reasoning", diff, prompt, "label", ans, labels=sorted(people), distractors=wrong)

    items: list[Item] = []
    n_week = round(per_level * 0.6)
    for diff in DIFFICULTIES:
        items += _unique(lambda d=diff: weekday(d), n_week)
        items += _unique(lambda d=diff: ordering(d), per_level - n_week)
    return items


# --------------------------------------------------------------------------- build, split, check

def _unique(gen, n: int, max_tries: int = 5000) -> list[Item]:
    seen: set[str] = set()
    out: list[Item] = []
    tries = 0
    while len(out) < n and tries < max_tries:
        tries += 1
        it = gen()
        key = normalise_prompt(it.prompt)
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    if len(out) < n:
        raise RuntimeError(f"could only generate {len(out)} unique items, wanted {n}")
    return out


def build_dataset(seed: int = 7, per_level: dict[str, int] | None = None) -> list[Item]:
    per_level = per_level or {"math": 30, "extraction": 25, "classification": 25, "factual_qa": 15, "reasoning": 25}
    rng = random.Random(seed)
    items = (_math_items(rng, per_level["math"]) + _extraction_items(rng, per_level["extraction"])
             + _classification_items(rng, per_level["classification"]) + _factual_items(per_level["factual_qa"])
             + _reasoning_items(rng, per_level["reasoning"]))
    counters: dict[str, int] = defaultdict(int)
    for it in items:
        counters[it.category] += 1
        it.id = f"{it.category}-{counters[it.category]:04d}"
    dupes = find_exact_duplicates(items)
    if dupes:
        raise RuntimeError(f"duplicate prompts in dataset: {dupes[:3]}")
    return items


def stratified_split(items: list[Item], test_share: float = 0.4, seed: int = 7) -> list[Item]:
    """Assign train/test within every (category, difficulty) cell so both splits have the same mix."""
    rng = random.Random(seed)
    cells: dict[tuple[str, str], list[Item]] = defaultdict(list)
    for it in items:
        cells[(it.category, it.difficulty)].append(it)
    for key in sorted(cells):
        group = sorted(cells[key], key=lambda x: x.id)
        rng.shuffle(group)
        n_test = round(len(group) * test_share)
        for i, it in enumerate(group):
            it.split = "test" if i < n_test else "train"
    return items


def find_exact_duplicates(items: list[Item]) -> list[tuple[str, str]]:
    seen: dict[str, str] = {}
    dupes = []
    for it in items:
        key = hashlib.sha1(normalise_prompt(it.prompt).encode()).hexdigest()
        if key in seen:
            dupes.append((seen[key], it.id))
        else:
            seen[key] = it.id
    return dupes


def _shingles(text: str, k: int = 5) -> set[str]:
    t = normalise_prompt(text)
    return {t[i:i + k] for i in range(max(1, len(t) - k + 1))}


def leakage_report(items: list[Item], near_dup_threshold: float = 0.9) -> dict:
    """Check that no test prompt also appears in train.

    exact_overlap must be zero (hard failure). near_duplicates counts test prompts whose
    character 5-gram Jaccard similarity with some train prompt is at or above the threshold;
    for templated categories this is expected and is reported, not treated as an error.
    """
    train = [it for it in items if it.split == "train"]
    test = [it for it in items if it.split == "test"]
    train_keys = {normalise_prompt(it.prompt) for it in train}
    exact = [it.id for it in test if normalise_prompt(it.prompt) in train_keys]

    train_sh = [(it, _shingles(it.prompt)) for it in train]
    near: dict[str, int] = defaultdict(int)
    for it in test:
        sh = _shingles(it.prompt)
        for other, osh in train_sh:
            if other.category != it.category:
                continue
            j = len(sh & osh) / len(sh | osh)
            if j >= near_dup_threshold:
                near[it.category] += 1
                break
    return {
        "n_train": len(train),
        "n_test": len(test),
        "exact_overlap": exact,
        "near_duplicates_by_category": dict(near),
        "near_dup_threshold": near_dup_threshold,
    }


def save_items(items: list[Item], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(it.to_json() + "\n")


def load_items(path: Path) -> list[Item]:
    with path.open(encoding="utf-8") as f:
        return [Item.from_dict(json.loads(line)) for line in f if line.strip()]
