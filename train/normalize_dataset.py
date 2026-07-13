import csv
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OLD = ROOT / "Moon-MC-Dataset"
NEW = ROOT / "data"


def main():
    proc = NEW / "processed"
    proc.mkdir(exist_ok=True)

    # Rename Moon-MC-Dataset to data if not already done
    if OLD.exists():
        if NEW.exists():
            print(f"{NEW} already exists, remove it first")
            sys.exit(1)
        print(f"rename {OLD.name} -> {NEW.name}")
        OLD.rename(NEW)
    elif not NEW.exists():
        print(f"{OLD} not found, nothing to normalize")
        sys.exit(1)

    # Combine zh_cn.json and cfpa_zh_cn_glossary.csv into translations.csv (key, zh_cn)
    translations_csv = NEW / "translations.csv"
    if not translations_csv.exists():
        translations = {}
        zh_cn_json = NEW / "zh_cn.json"
        if zh_cn_json.exists():
            with zh_cn_json.open(encoding="utf-8") as f:
                for k, v in json.load(f).items():
                    translations[k] = v
            zh_cn_json.unlink()

        glossary = NEW / "cfpa_zh_cn_glossary.csv"
        if glossary.exists():
            with glossary.open(encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    translations[row["key"]] = row["zh_cn"]
            glossary.unlink()

        with translations_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["key", "zh_cn"])
            for k in sorted(translations):
                writer.writerow([k, translations[k]])

        # corpus.txt = all Chinese strings (data for LM / char2pinyin)
        with (proc / "corpus.txt").open("w", encoding="utf-8") as f:
            for v in translations.values():
                line = v.strip()
                if line:
                    f.write(line + "\n")
        del translations

    # Rename legacy files to neutral names
    for old_name, new_name in [
        ("lm_corpus.txt", "corpus.txt"),
        ("jieba_user_dict.txt", "user_dict.txt"),
    ]:
        old = proc / old_name
        new = proc / new_name
        if old.exists():
            if new.exists():
                old.unlink()
            else:
                old.rename(new)

    # lexicon_pinyin.csv -> pinyin_lexicon.csv (only term, pinyin)
    pinyin_old = proc / "lexicon_pinyin.csv"
    pinyin_new = proc / "pinyin_lexicon.csv"
    if pinyin_old.exists():
        if pinyin_new.exists():
            pinyin_new.unlink()
        seen = set()
        with pinyin_old.open(encoding="utf-8-sig") as fin, pinyin_new.open("w", encoding="utf-8", newline="") as fout:
            reader = csv.DictReader(fin)
            writer = csv.writer(fout)
            writer.writerow(["term", "pinyin"])
            for row in reader:
                term = row["term"]
                if term in seen:
                    continue
                seen.add(term)
                writer.writerow([term, row["pinyin"]])
        pinyin_old.unlink()

    # Remove metadata-only / generated files
    for name in ["lexicon_names.csv", "tok_cache.pkl"]:
        p = proc / name
        if p.exists():
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
    ngram_torch = proc / "ngram_torch"
    if ngram_torch.exists():
        shutil.rmtree(ngram_torch)

    print("normalized dataset ready at", NEW)
    print(" kept: data/translations.csv")
    print("       data/processed/corpus.txt")
    print("       data/processed/user_dict.txt")
    print("       data/processed/pinyin_lexicon.csv")


if __name__ == "__main__":
    main()
