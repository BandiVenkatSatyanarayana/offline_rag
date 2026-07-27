import os
import re
import json


INPUT_FILE = "data/clean_text.txt"
OUTPUT_FILE = "data/chunks.json"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 180


def split_text(text, chunk_size, overlap):
    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start = end - overlap

        if start < 0:
            start = 0

    return chunks


def read_pages(clean_text):
    pages = []
    current_page = None
    current_lines = []

    lines = clean_text.splitlines()

    for line in lines:
        page_match = re.match(r"^PAGE\s+(\d+)", line.strip())

        if page_match:
            if current_page is not None:
                pages.append(
                    {
                        "page": current_page,
                        "text": "\n".join(current_lines).strip()
                    }
                )

            current_page = int(page_match.group(1))
            current_lines = []
        else:
            if current_page is not None:
                current_lines.append(line)

    if current_page is not None:
        pages.append(
            {
                "page": current_page,
                "text": "\n".join(current_lines).strip()
            }
        )

    return pages


def main():
    if not os.path.exists(INPUT_FILE):
        print("ERROR:", INPUT_FILE, "not found")
        print("First run: python 02_clean_text.py")
        return

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as file:
        clean_text = file.read()

    pages = read_pages(clean_text)

    all_chunks = []
    chunk_id = 1

    for page in pages:
        page_number = page["page"]
        page_text = page["text"]

        page_chunks = split_text(
            page_text,
            CHUNK_SIZE,
            CHUNK_OVERLAP
        )

        for chunk_text in page_chunks:
            all_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "page": page_number,
                    "text": chunk_text
                }
            )

            chunk_id += 1

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            all_chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("CHUNKING COMPLETED")
    print("Saved to:", OUTPUT_FILE)
    print("Total pages:", len(pages))
    print("Total chunks:", len(all_chunks))

    if all_chunks:
        print("\nFirst chunk preview:\n")
        print(all_chunks[0]["text"][:1000])


if __name__ == "__main__":
    main()