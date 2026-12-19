from __future__ import annotations

import csv
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

from config import load_config, resolve_path
from classifier.model import DEFAULT_PROMPT_TEMPLATE, LABELS

SEED = 42
RANK = {"A": 0, "B": 1, "C": 2}

UNIS = [
    ("NSU", "North South University", "নর্থ সাউথ ইউনিভার্সিটি", "nsu"),
    ("BRACU", "BRAC University", "ব্র্যাক ইউনিভার্সিটি", "brac"),
    ("AIUB", "American International University-Bangladesh", "এআইইউবি", "aiub"),
    ("UIU", "United International University", "ইউআইইউ", "uiu"),
    ("EWU", "East West University", "ইস্ট ওয়েস্ট ইউনিভার্সিটি", "ewu"),
    ("IUB", "Independent University, Bangladesh", "আইইউবি", "iub"),
    ("AUST", "Ahsanullah University of Science and Technology", "আহসানউল্লাহ ইউনিভার্সিটি", "aust"),
    ("DIU", "Daffodil International University", "ড্যাফোডিল ইন্টারন্যাশনাল ইউনিভার্সিটি", "diu"),
    ("SEU", "Southeast University", "সাউথইস্ট ইউনিভার্সিটি", "seu"),
    ("UAP", "University of Asia Pacific", "এশিয়া প্যাসিফিক ইউনিভার্সিটি", "uap"),
    ("SUB", "State University of Bangladesh", "স্টেট ইউনিভার্সিটি", "sub"),
    ("UITS", "University of Information Technology and Sciences", "ইউআইটিএস", "uits"),
    ("UU", "Uttara University", "উত্তরা ইউনিভার্সিটি", "uu"),
]

PROGRAMS = ["CSE", "BBA", "EEE", "LLB", "Architecture", "Pharmacy", "English", "Economics", "Civil"]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_training_data(rng: random.Random) -> list[tuple[str, str]]:
    """Build a diverse, balanced A/B/C dataset (English, typos, Bangla, Banglish).

    Kept strictly disjoint from data/eval/classifier_test.csv.
    """
    a_samples: list[str] = [
        # Greetings / social / thanks
        "hi", "hey", "yo", "hi there", "good afternoon", "good evening", "assalamu alaikum", "salam",
        "thanks", "thank you", "thx", "awesome thanks", "bye", "goodbye", "see you", "ok", "okay", "cool",
        "nice", "great", "got it", "understood", "sure", "no problem", "that helps", "you are helpful",
        "হাই", "সালাম", "আসসালামু আলাইকুম", "ধন্যবাদ", "অনেক ধন্যবাদ", "ঠিক আছে", "আচ্ছা", "বাই", "কেমন আছো?",
        "ki obostha", "kemon achen", "dhonnobad", "assalamu alaikum vai", "bhai kemon aso",
        # Personal statements (including uni names — MUST stay A!)
        "my name is Tanvir", "call me Rakib", "I am Nabila from Dhaka", "I am a college student",
        "I finished HSC this year", "I just passed my exams", "what is my name", "do you remember me?",
        "what did I just say?", "which university did I mention?", "I am planning to study engineering",
        "what am I doing?", "who am I?", "remember that I like coding", "talk to me in bangla",
        "please reply in banglish", "can you speak english?", "switch back to english",
        "আমার নাম তানভীর", "আমি এইচএসসি পাস করেছি", "আমার নাম কী মনে আছে?", "আমি কোথায় পড়ি?",
        "ইংরেজিতে উত্তর দাও", "বাংলায় বলো", "তুমি কে?", "তোমার নাম কী?", "তুমি কী করতে পারো?",
        "amar nam rakib", "ami dhaka te thaki", "ami hsc diyechi", "amar nam ki", "tumi ke",
        # General academic knowledge (no university-specific lookup)
        "what is a CGPA?", "how is GPA calculated in Bangladesh?", "what does prerequisite mean?",
        "explain major and minor in university", "what is an elective course?", "what is a lab course?",
        "what is a semester break?", "how many years is a bachelor degree?", "what is an honours degree?",
        "difference between BSc and BA", "what is a thesis vs project?", "what does dropout mean?",
        "how to write a personal statement?", "tips to stay focused while studying",
        "what is the difference between public and private universities in general?",
        "how does credit transfer work in general?", "what is academic probation generally?",
        "what is a dean's list?", "what are soft skills needed for CSE?", "should I study CSE or EEE in general?",
        "ক্রেডিট আওয়ার মানে কী?", "সিজিপিএ কীভাবে হিসাব করে?", "মেজর এবং মাইনর কী?",
        "অনার্স ডিগ্রি কত বছরের?", "থিসিস আর প্রজেক্টের পার্থক্য কী?",
        "cgpa kibhabe calculate kore", "major ar minor ki jinish", "credit hour mane ki",
        "semester system bhalo naki trimester system", "bachelor degree koto bochorer hoy",
        # Assistant meta
        "what can you do", "how do you work", "are you a chatbot", "are you real", "help me",
        "can you help me choose a university?", "hello assistant", "hey uniassist",
    ]
    # Add diverse personal statements mentioning universities -> STILL A (no fact requested)
    stmt_templates = [
        "I study at {name}", "I am currently enrolled at {short}", "I go to {short}",
        "my brother studies in {code}", "my sister got admitted to {short}", "I love {short}",
        "I graduated from {code}", "I visited {short} campus yesterday", "my dream is {name}",
        "i read in {short}", "i am studying in {code}", "my friend is in {short}",
        "আমি {bn} তে পড়ি", "আমার ভাই {bn} তে পড়ে", "আমার বন্ধু {bn} তে ভর্তি হয়েছে",
        "ami {short} e pori", "amar bon {short} te pore", "ami {short} e admitted hoyechi",
    ]
    for code, name, bn, short in UNIS:
        for tmpl in rng.sample(stmt_templates, k=5):
            a_samples.append(tmpl.format(code=code, name=name, bn=bn, short=short))

    # B: single university, focused fact (including typos, Bangla, Banglish)
    b_templates_en = [
        "{code} tuition fee per credit for {prog}?",
        "What is the admission fee at {name}?",
        "how many credits needed for {code} {prog}?",
        "what is the cradit need for {short} {prog}",
        "{short} tution fee koto for {prog}",
        "minimum GPA required for {code} {prog} admission?",
        "what is the admision deadline of {code}?",
        "{name} scholarship policy for merit students",
        "waiver rules at {code} for HSC GPA 5",
        "required documents for {short} undergraduate admission",
        "does {code} offer {prog}?",
        "what is the grading policy of {code}?",
        "{code} credit transfer requirements?",
        "how to apply online at {name}?",
        "{short} semester fee and lab fee for {prog}?",
        "admission test syllabus and structure for {code}",
        "attendance requirement at {code}?",
        "what is the elgibility for {short} {prog}?",
        "tell me about {code} {prog} program cost",
        "is there any sibling waiver at {code}?",
        "{short} scholership and financial aid info",
        "total credits for {prog} at {name}",
        "{code} latest admission notice and dates",
        "late registration fee at {code}?",
    ]
    b_templates_bn = [
        "{bn} তে {prog} পড়তে কত টাকা লাগে?",
        "{bn} ভর্তি ফি কত?",
        "{bn} এ স্কলারশিপের নিয়ম কী?",
        "{bn} এর আবেদনের শেষ তারিখ কবে?",
        "{bn} এ ভর্তি হতে কত জিপিএ লাগে?",
        "{bn} এর ক্রেডিট ফি কত?",
        "{bn} তে {prog} ডিপার্টমেন্ট আছে কি?",
        "{bn} এ ওয়েভার পাওয়ার শর্ত কী?",
    ]
    b_templates_banglish = [
        "{short} te {prog} er per credit fee koto?",
        "{short} er admission fee koto?",
        "{short} te scholarship kivabe pabo?",
        "{short} er admission form price koto?",
        "{short} te {prog} porte total koto khoroch hobe?",
        "{short} er apply er last date kobe?",
        "{short} te gpa koto lagbe {prog} er jonno?",
        "{short} er waiver policy ki?",
        "{short} er credit transfer kora jay?",
        "{short} te admission test kivabe hoy?",
    ]
    b_samples: list[str] = [
        "What is the latest admission deadline?",
        "What is the general tuition fee structure?",
        "when does Spring 2027 admission open?",
        "minimum SSC HSC GPA for pharmacy admission?",
        "how to submit admission documents online?",
        "what documents are needed for O-level applicants?",
    ]
    for code, name, bn, short in UNIS:
        for tmpl in rng.sample(b_templates_en, k=8):
            b_samples.append(tmpl.format(code=code, name=name, bn=bn, short=short, prog=rng.choice(PROGRAMS)))
        for tmpl in rng.sample(b_templates_bn, k=3):
            b_samples.append(tmpl.format(code=code, name=name, bn=bn, short=short, prog=rng.choice(PROGRAMS)))
        for tmpl in rng.sample(b_templates_banglish, k=4):
            b_samples.append(tmpl.format(code=code, name=name, bn=bn, short=short, prog=rng.choice(PROGRAMS)))

    # C: multi-step, 2+ universities, multi-criteria, or personal constraints (GPA/budget)
    c_samples: list[str] = []
    pair_templates_en = [
        "compare {c1} and {c2} for {prog}",
        "{c1} vs {c2} tuition fees for {prog}",
        "which one is better {s1} or {s2} for {prog}?",
        "which one is cheaper {c1} or {c2} for costing?",
        "compare admission requirements of {c1} and {c2}",
        "difference between {c1} and {c2} scholarships",
        "what is the cost of {prog} and {prog2} in {c1} and {c2}?",
        "compare {c1} and {c2} grading system and waivers",
        "should I choose {n1} or {n2} for {prog}?",
        "{s1} or {s2} which is better for limited budget?",
        "compare {c1}, {c2}, and {c3} for {prog}",
        "tuition fee, deadline and scholarship of {c1} and {c2}",
    ]
    pair_templates_banglish = [
        "{s1} ar {s2} er moddhe konta bhalo {prog} er jonno?",
        "{s1} naki {s2} te khoroch kom?",
        "{s1} ar {s2} er tuition fee tulona koro",
        "{s1} ar {s2} er moddhe parthokko ki?",
        "{c1} te {prog} ar {prog2} er fee, deadline ar waiver koto?",
        "{s1} ar {s2} kon university te waiver beshi?",
    ]
    pair_templates_bn = [
        "{b1} এবং {b2} এর মধ্যে তুলনা করো",
        "{b1} আর {b2} এর টিউশন ফির পার্থক্য কী?",
        "{b1} ও {b2} এর মধ্যে {prog} পড়ার জন্য কোনটি ভালো?",
        "{b1} এবং {b2} এর ভর্তি যোগ্যতা ও স্কলারশিপ তুলনা করো",
        "{b1} এ {prog} এর ফি, ডেডলাইন ও স্কলারশিপ কত?",
    ]
    for _ in range(90):
        u1, u2, u3 = rng.sample(UNIS, k=3)
        p1, p2 = rng.sample(PROGRAMS, k=2)
        tmpl = rng.choice(pair_templates_en)
        c_samples.append(tmpl.format(
            c1=u1[0], n1=u1[1], b1=u1[2], s1=u1[3],
            c2=u2[0], n2=u2[1], b2=u2[2], s2=u2[3],
            c3=u3[0], prog=p1, prog2=p2,
        ))
    for _ in range(45):
        u1, u2 = rng.sample(UNIS, k=2)
        p1, p2 = rng.sample(PROGRAMS, k=2)
        tmpl = rng.choice(pair_templates_banglish)
        c_samples.append(tmpl.format(
            c1=u1[0], b1=u1[2], s1=u1[3],
            c2=u2[0], b2=u2[2], s2=u2[3],
            prog=p1, prog2=p2,
        ))
    for _ in range(45):
        u1, u2 = rng.sample(UNIS, k=2)
        p1 = rng.choice(PROGRAMS)
        tmpl = rng.choice(pair_templates_bn)
        c_samples.append(tmpl.format(
            c1=u1[0], b1=u1[2], s1=u1[3],
            c2=u2[0], b2=u2[2], s2=u2[3],
            prog=p1,
        ))
    # Multi-criteria single-uni & personal constraints (GPA, budget, recommendations)
    constraint_samples = [
        "my GPA is 3.8, which universities can I apply to?",
        "my budget is 6 lakh taka, suggest private universities for CSE",
        "with SSC 4.5 and HSC 4.2 where can I get admission in BBA?",
        "which private university has the lowest tuition fee for CSE?",
        "which university gives the best scholarship for 5.00 GPA?",
        "I have a budget of 9 lakh, compare best options for EEE",
        "list universities accepting GPA 3.0 in SSC and HSC",
        "where can I get maximum waiver with O-level 4 A's?",
        "find affordable universities for Pharmacy in Dhaka",
        "compare tuition fee, admission fee, and waiver options at BRACU",
        "tell me NSU fee, eligibility, deadline, and scholarship together",
        "give me full comparison of cost and requirements for AIUB BBA and CSE",
        "amar gpa 3.5, kon university te bhorti hote parbo?",
        "amar budget 7 lakh, cse er jonno konta bhalo hobe?",
        "ssc 4.0 ar hsc 3.8 niye kon university te apply korte parbo?",
        "golden A+ thakle kon university te beshi waiver dey?",
        "কম খরচে বিবিএ পড়ার জন্য কোন প্রাইভেট বিশ্ববিদ্যালয় ভালো?",
        "আমার জিপিএ ৪.০ এবং বাজেট ৮ লাখ, কোথায় সিএসই পড়তে পারি?",
        "কোন ইউনিভার্সিটিতে স্কলারশিপ সবচেয়ে বেশি পাওয়া যায়?",
        "এসএসসি ৩.৫ এবং এইচএসসি ৩.২ নিয়ে কোথায় আবেদন করা যাবে?",
    ]
    c_samples.extend(constraint_samples)

    # Deduplicate and balance counts
    def uniq(items: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for x in items:
            k = x.strip().lower()
            if k and k not in seen:
                seen.add(k)
                out.append(x.strip())
        return out

    a_u, b_u, c_u = uniq(a_samples), uniq(b_samples), uniq(c_samples)
    target = min(len(a_u), len(b_u), len(c_u))
    # Keep slightly more B/C or exact balanced
    rng.shuffle(a_u)
    rng.shuffle(b_u)
    rng.shuffle(c_u)
    pairs = [(q, "A") for q in a_u[:target]] + [(q, "B") for q in b_u[:target]] + [(q, "C") for q in c_u[:target]]
    rng.shuffle(pairs)
    return pairs


class RouterDataset(Dataset):
    def __init__(self, pairs: list[tuple[str, str]], tokenizer, prompt_template: str, max_length: int = 256):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.prompt_template = prompt_template.rstrip("\n")
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        q, lbl = self.pairs[idx]
        prompt = self.prompt_template.format(q=q)
        enc = self.tokenizer(
            prompt,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        target = self.tokenizer(lbl, add_special_tokens=True, return_tensors="pt")["input_ids"].squeeze(0)
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": target,
        }


def compute_metrics(rows: list[dict], preds: list[str]) -> dict:
    cm = {g: {p: 0 for p in LABELS} for g in LABELS}
    lang_ok: Counter[str] = Counter()
    lang_tot: Counter[str] = Counter()
    under = 0
    correct = 0

    for row, pred in zip(rows, preds):
        gold = row["label"]
        lang = row.get("language", "unknown")
        cm[gold][pred] += 1
        lang_tot[lang] += 1
        if pred == gold:
            correct += 1
            lang_ok[lang] += 1
        if RANK[pred] < RANK[gold]:
            under += 1

    f1s = {}
    for c in LABELS:
        tp = cm[c][c]
        fp = sum(cm[g][c] for g in LABELS if g != c)
        fn = sum(cm[c][p] for p in LABELS if p != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s[c] = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    n = len(rows)
    return {
        "n": n,
        "accuracy": correct / n if n else 0.0,
        "macro_f1": sum(f1s.values()) / 3.0,
        "per_class_f1": f1s,
        "per_lang_acc": {l: lang_ok[l] / lang_tot[l] for l in sorted(lang_tot)},
        "under_routing_rate": under / n if n else 0.0,
        "cm": cm,
    }


@torch.inference_mode()
def evaluate_model(model, tokenizer, rows: list[dict], prompt_template: str, device: torch.device, max_length: int = 256) -> tuple[dict, list[str]]:
    model.eval()
    label_ids = [tokenizer.encode(l, add_special_tokens=False)[0] for l in LABELS]
    dec_start = model.config.decoder_start_token_id if model.config.decoder_start_token_id is not None else tokenizer.pad_token_id
    prompt_tmpl = prompt_template.rstrip("\n")
    preds: list[str] = []

    for row in rows:
        enc = tokenizer(
            prompt_tmpl.format(q=row["question"].strip()),
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        ).to(device)
        dec_in = torch.tensor([[dec_start]], dtype=torch.long, device=device)
        logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], decoder_input_ids=dec_in).logits[0, 0]
        abc = torch.tensor([logits[i] for i in label_ids], dtype=torch.float32)
        pred = LABELS[int(torch.argmax(abc).item())]
        preds.append(pred)
    return compute_metrics(rows, preds), preds


def print_metrics(title: str, m: dict) -> None:
    print(f"\n=== {title} (n={m['n']}) ===")
    print(f"  Accuracy:           {m['accuracy']:.4f} ({m['accuracy']*100:.1f}%)")
    print(f"  Macro-F1:           {m['macro_f1']:.4f}")
    print(f"  Under-routing rate: {m['under_routing_rate']:.4f} ({m['under_routing_rate']*100:.1f}%)")
    print(f"  Per-class F1:       " + "  ".join(f"{k}={v:.3f}" for k, v in m["per_class_f1"].items()))
    print(f"  Per-language acc:   " + "  ".join(f"{k}={v*100:.1f}%" for k, v in m["per_lang_acc"].items()))
    print("  Confusion matrix (rows=gold, cols=pred):")
    print("        A    B    C")
    for g in LABELS:
        print(f"    {g}: {m['cm'][g]['A']:3d}  {m['cm'][g]['B']:3d}  {m['cm'][g]['C']:3d}")


def load_test_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    set_seed(SEED)
    rng = random.Random(SEED)
    cfg = load_config()
    cls_cfg = cfg["classifier"]
    model_dir = resolve_path(cls_cfg["model_dir"])
    backup_dir = resolve_path("models/adaptive_rag_flan_t5_small_orig")
    test_csv = resolve_path("data/eval/classifier_test.csv")
    prompt_template = cls_cfg.get("prompt_template", DEFAULT_PROMPT_TEMPLATE)
    max_length = int(cls_cfg.get("max_length", 256))

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    # Backup original model once
    if not backup_dir.exists():
        shutil.copytree(model_dir, backup_dir)
        print(f"Backed up original model to {backup_dir}")

    test_rows = load_test_csv(test_csv)
    test_qs_lower = {r["question"].strip().lower() for r in test_rows}

    # Build train/val split strictly disjoint from held-out test CSV
    all_pairs = [(q, l) for q, l in build_training_data(rng) if q.strip().lower() not in test_qs_lower]
    rng.shuffle(all_pairs)
    val_size = max(45, int(len(all_pairs) * 0.15))
    val_pairs = all_pairs[:val_size]
    train_pairs = all_pairs[val_size:]
    print(f"Train samples: {len(train_pairs)} {dict(sorted(Counter(l for _, l in train_pairs).items()))}")
    print(f"Val samples:   {len(val_pairs)} {dict(sorted(Counter(l for _, l in val_pairs).items()))}")
    print(f"Test samples:  {len(test_rows)} {dict(sorted(Counter(r['label'] for r in test_rows).items()))}")

    # Load from backup so retraining is always reproducible
    tokenizer = AutoTokenizer.from_pretrained(str(backup_dir))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(backup_dir)).to(device)

    # Baseline evaluation BEFORE fine-tuning
    before_m, _ = evaluate_model(model, tokenizer, test_rows, prompt_template, device, max_length)
    print_metrics("BEFORE (original checkpoint)", before_m)

    # Fine-tune using exact prompt and first-token target cross-entropy
    train_ds = RouterDataset(train_pairs, tokenizer, prompt_template, max_length)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)

    epochs = 6
    lr = 2e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)

    val_rows = [{"question": q, "label": l, "language": "val"} for q, l in val_pairs]
    best_f1 = -1.0
    best_state = None

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())

        val_m, _ = evaluate_model(model, tokenizer, val_rows, prompt_template, device, max_length)
        print(
            f"Epoch {ep}/{epochs} | loss={total_loss/len(train_loader):.4f} "
            f"| val_acc={val_m['accuracy']:.3f} | val_macro_f1={val_m['macro_f1']:.3f} "
            f"| val_under={val_m['under_routing_rate']:.3f}"
        )
        if val_m["macro_f1"] >= best_f1:
            best_f1 = val_m["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    # Evaluate AFTER fine-tuning on the exact same held-out test set
    after_m, after_preds = evaluate_model(model, tokenizer, test_rows, prompt_template, device, max_length)
    print_metrics("AFTER (retrained FLAN-T5-small)", after_m)
    print(f"\nTraining time: {train_s:.1f}s | Best val Macro-F1: {best_f1:.4f}")

    # Show any remaining mistakes on held-out test set
    errors = [(r, p) for r, p in zip(test_rows, after_preds) if r["label"] != p]
    if errors:
        print(f"\nRemaining test errors ({len(errors)}/{len(test_rows)}):")
        for r, p in errors:
            print(f"  [{r['language']}] gold={r['label']} pred={p} | {r['question']}")

    # Save best model to model_dir
    model.cpu().save_pretrained(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    print(f"\nSaved improved classifier to {model_dir} (original backup kept at {backup_dir})")


if __name__ == "__main__":
    main()
