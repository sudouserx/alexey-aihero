import io
import zipfile
import requests
import frontmatter
import os
from groq import Groq
from tqdm.auto import tqdm
from minsearch import Index

client = Groq(
    api_key=os.environ.get("GROQ_API_KEY"),
)

index = Index(
    text_fields=["chunk", "title", "description", "filename"],
    keyword_fields=[]
)

def llm(prompt, model="llama-3.3-70b-versatile"):
    response = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        model=model
    )

    return response.choices[0].message.content

prompt_template = """
Split the provided document into logical sections
that make sense for a Q&A system.

Each section should be self-contained and cover
a specific topic or concept.

<DOCUMENT>
{document}
</DOCUMENT>

Use this format:

## Section Name

Section content with all relevant details

---

## Another Section Name

Another section content

---
""".strip()


def read_repo_data(repo_owner,repo_name):
    # Download and parse all markdown files from a github repository
    prefix = 'https://codeload.github.com'
    url = f'{prefix}/{repo_owner}/{repo_name}/zip/refs/heads/main'
    resp = requests.get(url)

    if resp.status_code != 200:
        raise Exception(f"Failed to download repository: {resp.status_code}")

    repo_data = []

    # create zipfile from the downloaded content
    zf = zipfile.ZipFile(io.BytesIO(resp.content))

    # loop through the zipfile and parse each file 
    for file_info in zf.infolist():
        filename = file_info.filename.lower()

        # only process markdown files
        if not (filename.endswith('.md') or filename.endswith('.mdx')):
            continue

        try:        
            # read and parse each file
            with zf.open(file_info) as f_in:
                content = f_in.read()
                post = frontmatter.loads(content)
                data = post.to_dict()
                data['filename'] = filename
                repo_data.append(data)
        except Exception as e:
            print(f"Error processing {filename} : {e}")
            continue
    zf.close()
    return repo_data

def sliding_window(seq, size, step):
    if size <= 0 or step <= 0:
        raise ValueError("size and step must be positive")

    n = len(seq)
    result = []

    for i in range(0, n, step):
        chunk = seq[i:i+size]
        result.append({'start':i, 'chunk': chunk})
        if i + size >= n:
            break

    return result

def intelligent_chunking(text):
    prompt = prompt_template.format(document=text)
    response = llm(prompt)
    sections = response.split('---')
    sections = [s.strip() for s in sections if s.strip()]
    return sections



# dtc_faq = read_repo_data('DataTalksClub', 'faq')
# dtc_chunks = []
# for doc in tqdm(dtc_faq):
#     doc_copy = doc.copy()
#     doc_content = doc_copy.pop('content')
#     # chunks = sliding_window(doc_content, 2000, 1000)
#     sections = intelligent_chunking(doc_content)
#     for section in sections:
#         section_doc = doc_copy.copy()
#         section_doc['section'] = section
#         dtc_chunks.append(section_doc)
# print(dtc_chunks[0])

evidently_docs = read_repo_data('evidentlyai', 'docs')
evidently_chunks = []

for doc in tqdm(evidently_docs):
    doc_copy = doc.copy()
    doc_content = doc_copy.pop('content')
    chunks = sliding_window(doc_content, 2000, 1000)
    for chunk in chunks:
        chunk.update(doc_copy)
    evidently_chunks.extend(chunks)


# fit the chunk in the index
index.fit(evidently_chunks)

query = 'What should be in a test dataset for AI evaluation?'
results = index.search(query)
print(results)


