import json, random, glob, itertools
random.seed(1)
DEV = [json.loads(l) for l in open(glob.glob("/kaggle/input/**/dev.jsonl", recursive=True)[0])]
NAME_TYPE = "name"   # the kit's answer type for a person's name (see evaluate.py ANSWER_TYPES)
NAMES = ["Asha", "Ravi", "Meera", "Kabir", "Divya", "Arjun", "Leela", "Pooja", "Gaurav"]
WORDS = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}


def row(i, family, q, steps, ans):
    return {"id": f"{family}-{i}", "family": family, "difficulty": 2, "answer_type": NAME_TYPE,
            "question": q, "answer": ans, "solution": steps + f"\nANSWER: {ans}"}


def ranking(i):
    order = random.sample(NAMES, random.randint(5, 7))
    clues = [f"{a} is taller than {b}." for a, b in zip(order, order[1:])]
    random.shuffle(clues)
    k = random.randint(2, 5)
    q = " ".join(clues) + f" Who is the {WORDS[k]} tallest? Answer with just the name."
    steps = ("Link the clues from tallest to shortest: " + " > ".join(order)
             + f". The {WORDS[k]} in this order is {order[k-1]}.")
    return row(i, "ranking", q, steps, order[k-1])


def swaps(i):
    line = random.sample(NAMES, 5)
    q = "People stand in a line from front to back: " + ", ".join(line) + "."
    steps = "Start: " + ", ".join(line) + "."
    for _ in range(3):
        a, b = random.sample(range(5), 2)
        x, y = line[a], line[b]
        line[a], line[b] = y, x
        q += f" Then {x} and {y} swap places."
        steps += f" Swap {x} and {y}: " + ", ".join(line) + "."
    k = random.randint(1, 5)
    q += f" Who is now {WORDS[k]} from the front? Answer with just the name."
    return row(i, "swaps", q, steps, line[k-1])


def save(name, rows):
    with open(f"/kaggle/working/{name}", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


ranking_rows = [ranking(i) for i in range(2000)]
heldout_rows = [swaps(i) for i in range(300)]

# ---- answer check by brute force (only for making puzzles; nothing here runs at inference) ----
bad = 0
for r in ranking_rows:
    clues = [c.split(" is taller than ") for c in r["question"].split(" Who is")[0].split(". ") if c]
    clues = [(a.strip(" ."), b.strip(" .")) for a, b in clues]
    people = sorted({p for c in clues for p in c})
    k = next(n for n, w in WORDS.items() if f"the {w} tallest" in r["question"])
    answers = {p[k - 1] for p in itertools.permutations(people)
               if all(p.index(a) < p.index(b) for a, b in clues)}
    bad += answers != {r["answer"]}
for r in heldout_rows:
    q = r["question"]
    line = q.split("front to back: ")[1].split(".")[0].split(", ")
    for part in q.split(" Then ")[1:]:
        x, y = part.split(" swap places")[0].split(" and ")
        a, b = line.index(x), line.index(y)
        line[a], line[b] = line[b], line[a]
    k = next(n for n, w in WORDS.items() if f"now {w} from the front" in q)
    bad += line[k - 1] != r["answer"]
print("puzzles with a wrong or non-unique answer:", bad)   # must be 0

save("new_ranking.jsonl", ranking_rows)
save("heldout.jsonl", heldout_rows)
print("saved", len(ranking_rows), "ranking and", len(heldout_rows), "held-out puzzles; answer type:", NAME_TYPE)
print(json.dumps(ranking_rows[0], indent=1))
print(json.dumps(heldout_rows[0], indent=1))
