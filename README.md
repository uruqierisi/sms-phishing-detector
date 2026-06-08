# 🛡️ Detektor Mashtrimi SMS

Aplikacion i inteligjencës artificiale që identifikon mesazhe SMS mashtruese (phishing/spam) **në shqip dhe anglisht**, i ndërtuar si projekt akademik për kursin **Bazat e Inteligjencës Artificiale**.

---

## Si funksionon

### 1. Dataseti
Modeli është trajnuar mbi **5,668 mesazhe SMS**:
- **5,572 anglisht** — nga koleksioni publik [UCI SMS Spam Collection](https://archive.ics.uci.edu/ml/datasets/sms+spam+collection)
- **96 shqip** — të shkruara me dorë: 56 spam (lotari, mashtrime bankare, çmime) dhe 40 mesazhe normale të përditshme

### 2. Përpunimi i tekstit — TF-IDF
Çdo mesazh konvertohet në një vektor numrash me **TF-IDF** (Term Frequency–Inverse Document Frequency) duke përdorur 1-gram dhe 2-gram (çifte fjalësh). Fjalët që shfaqen shpesh në spam por rrallë në mesazhet normale (p.sh. `fituar`, `klikoni`, `menjehere`, `win`, `free`) marrin peshë të lartë.

### 3. Veçoritë e sigurisë
Krahas TF-IDF, modeli shikon 6 sinjale strukturore të mesazhit:

| Veçori | Çfarë mat |
|--------|-----------|
| Ka URL/link | Lidhje të jashtme janë shenjë dyshimi |
| TLD i rrezikshëm | Prapashtesa si `.xyz`, `.tk`, `.ml`, `.gq` |
| Numër shifrave | Numra telefoni ose shuma të mëdha parash |
| Gjatësia e tekstit | Spam-i shpesh është i gjatë dhe i stërmbushur |
| Rezultat urgjence | Fjalë si `urime`, `tani`, `menjehere`, `fituar`, `win`, `free` |
| Simbole monetare | `€ $ £ EUR USD ALL` janë shenjë klasike mashtrimi |

### 4. Modeli
U krahasuan dy algoritme — **Naive Bayes** dhe **Logistic Regression**. Fituesi zgjidhet automatikisht sipas **spam recall** (sa spam kapet), sepse një mashtrim i humbur është më i rrezikshëm se një alarm i rremë.

| Model | Accuracy | Recall (spam) | F1 |
|-------|----------|---------------|----|
| MultinomialNB | 97.8% | 90.7% | 92.1% |
| **LogisticRegression** ✓ | **98.4%** | **94.4%** | **94.4%** |

---

## Struktura e projektit

```
├── app/
│   └── streamlit_app.py    # Aplikacioni web (entrypoint)
├── src/
│   ├── train.py            # Trajnimi dhe krahasimi i modeleve
│   ├── preprocess.py       # Pastrim teksti + train/test split
│   ├── features.py         # 6 veçoritë e sigurisë (sklearn transformer)
│   └── build_dataset.py    # Kombinon dataset-in anglisht + shqip
├── data/
│   ├── combined.csv        # Dataset i plotë (5,668 rreshta)
│   ├── albanian_scams.csv  # Dataset shqip i shkruar me dorë
│   └── raw/sms_spam.tsv    # UCI SMS Spam Collection origjinal
├── models/
│   └── phishing_model.pkl  # Modeli i trajnuar (Logistic Regression)
├── results/
│   └── confusion_matrix.png
├── requirements.txt
└── runtime.txt             # Python 3.12 për Streamlit Cloud
```

## Instalimi lokal

```bash
git clone https://github.com/USER/REPO.git
cd REPO
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Mac/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Ri-trajnimi i modelit (opsional)

```bash
python src/build_dataset.py   # rindërton data/combined.csv
python src/train.py           # trajnon dhe ruan models/phishing_model.pkl
```

## Teknologjitë

- **Python** · **scikit-learn** · **Streamlit**
- TF-IDF (1–2 gram) + Logistic Regression me `class_weight='balanced'`
- Dataset: UCI SMS Spam Collection + të dhëna origjinale shqip

---

*Projekt akademik — Bazat e Inteligjencës Artificiale*
