import re

def clean_text(text):

    # remove emails
    text = re.sub(r'\S+@\S+', ' ', text)

    # remove arXiv ids
    text = re.sub(r'arXiv:\S+', ' ', text)

    # remove references like [12]
    text = re.sub(r'\[\d+\]', ' ', text)

    # remove author lists (common in first page)
    text = re.sub(r'([A-Z][a-z]+ [A-Z][a-z]+∗?.*?Google.*?)+', ' ', text)

    # remove conference headers
    text = re.sub(r'Conference on Neural Information Processing Systems.*', ' ', text)

    # remove copyright text
    text = re.sub(r'Provided proper attribution.*?works.', ' ', text)

    # remove multiple dots
    text = re.sub(r'\.{2,}', ' ', text)

    # remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)

    return text.strip()