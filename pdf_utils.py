import fitz
import re


def clean_text(text):

    # remove emails
    text = re.sub(r'\S+@\S+', ' ', text)

    # remove references like [1], [12]
    text = re.sub(r'\[\d+\]', ' ', text)

    # remove arXiv ids
    text = re.sub(r'arXiv:\S+', ' ', text)

    # remove copyright text
    text = re.sub(r'Provided proper attribution.*?works.', ' ', text)

    # remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


def extract_text_from_pdf(file):

    doc = fitz.open(stream=file.read(), filetype="pdf")

    pages = []   # ✅ define list before using it

    for page_num, page in enumerate(doc):

        text_page = page.get_text()

        # remove noisy first page content
        if page_num == 0 and "Abstract" in text_page:
            text_page = text_page.split("Abstract")[-1]

        pages.append(text_page)

    text = " ".join(pages)

    text = clean_text(text)

    return text