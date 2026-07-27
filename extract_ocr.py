import os
import fitz
from rapidocr_onnxruntime import RapidOCR


PDF_PATH_1 = "data/yesterday.pdf"
PDF_PATH_2 = "yesterday.pdf"
OUTPUT_FILE = "data/ocr_output.txt"


def get_pdf_path():
    if os.path.exists(PDF_PATH_1):
        return PDF_PATH_1

    if os.path.exists(PDF_PATH_2):
        return PDF_PATH_2

    print("ERROR: PDF file not found.")
    print("Expected either:")
    print(PDF_PATH_1)
    print("or")
    print(PDF_PATH_2)
    return None


def extract_text_from_ocr_result(result):
    lines = []

    if not result:
        return lines

    for item in result:
        text = ""

       
        if isinstance(item, (list, tuple)):
            if len(item) >= 2:
                text = str(item[1])
            elif len(item) == 1:
                text = str(item[0])
        else:
            text = str(item)

        text = text.strip()

        if text:
            lines.append(text)

    return lines


def main():
    os.makedirs("data", exist_ok=True)

    pdf_file = get_pdf_path()

    if not pdf_file:
        return

    print("Using PDF:", pdf_file)

    ocr = RapidOCR()

    pdf = fitz.open(pdf_file)

    all_text = ""

    for page_index, page in enumerate(pdf, start=1):
        print(f"Processing page {page_index}/{len(pdf)}")

        pix = page.get_pixmap(
            matrix=fitz.Matrix(2, 2)
        )

        image_bytes = pix.tobytes("png")

        result, _ = ocr(image_bytes)

        page_lines = extract_text_from_ocr_result(result)

        all_text += "\n\n" + "=" * 80 + "\n"
        all_text += f"PAGE {page_index}\n"
        all_text += "=" * 80 + "\n\n"

        for line in page_lines:
            all_text += line + "\n"

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:
        file.write(all_text)

    print("\nOCR COMPLETED")
    print("Saved to:", OUTPUT_FILE)
    print("Total characters:", len(all_text))
    print("\nPreview:\n")
    print(all_text[:1000])


if __name__ == "__main__":
    main()