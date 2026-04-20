###IR Assignment 02
##23K-0039

# Vector Space Model - Information Retrieval

This is a Vector Space Model implementation for information retrieval using TF-IDF and cosine similarity on a corpus of speeches.

## How to Run

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Build the search indexes:
   ```
   py vsm.py --build
   ```

3. Run queries interactively:
   ```
   py vsm.py
   ```

4. Or run a single query:
   ```
   py vsm.py --query "your search query"
   ```

5. Or process queries from a file:
   ```
   py vsm.py --query-file data/queries.txt
   ```

## User Interface

### Tkinter GUI
Run the graphical user interface:
```
py main.py
```

### Streamlit Web UI
Run the web-based interface:
```
streamlit run main.py
```

## Options

- `--alpha`: Set cosine similarity threshold (default 0.0)
- `--topk`: Return top-k results

