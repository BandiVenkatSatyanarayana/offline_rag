import os
import re


INPUT_FILE = "data/ocr_output.txt"
OUTPUT_FILE = "data/clean_text.txt"


def clean_line(line):
    line = line.strip()

    
    if re.match(r"^PAGE\s+\d+", line):
        return line

   
    line = re.sub(r"[ \t]+", " ", line)

    
    line = re.sub(
        r"[^a-zA-Z0-9.,!?;:'\"()\[\]\-/%₹$&@#\n ]",
        " ",
        line
    )

    line = re.sub(r" +", " ", line)

    return line.strip()


def main():
    if not os.path.exists(INPUT_FILE):
        print("ERROR:", INPUT_FILE, "not found")
        print("First run: python 01_extract_ocr.py")
        return

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as file:
        lines = file.readlines()

    cleaned_lines = []

    for line in lines:
        cleaned = clean_line(line)

        if not cleaned:
            continue

        # Skip divider lines
        if set(cleaned) == {"="}:
            continue

        cleaned_lines.append(cleaned)

    clean_text = "\n".join(cleaned_lines)

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:
        file.write(clean_text)

    print("CLEANING COMPLETED")
    print("Saved to:", OUTPUT_FILE)
    print("Total characters:", len(clean_text))
    print("\nPreview:\n")
    print(clean_text[:1000])


if __name__ == "__main__":
    main()