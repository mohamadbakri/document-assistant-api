# Evaluation data

Create a JSONL file here after uploading documents. Each line must contain a question and one or more relevant document IDs:

    {"question":"What does the policy say about travel?","expected_document_ids":["document UUID"]}

Use the IDs returned by GET /documents. The evaluator ranks retrieval by Recall@k and mean reciprocal rank. Do not add real private documents or secrets to this repository.

