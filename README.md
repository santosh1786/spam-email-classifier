# Spam Email Classifier

Email spam detection using NLP preprocessing and ensemble methods

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Results

- Spam Detection pipeline with TF-IDF + ML
- Achieved ~88% F1-score
- Preprocessing: tokenization, stopword removal, TF-IDF

## Project Structure

```
├── main.py
├── src/
│   ├── data_loader.py
│   ├── model.py
│   └── utils.py
├── requirements.txt
└── README.md
```

## License

MIT
