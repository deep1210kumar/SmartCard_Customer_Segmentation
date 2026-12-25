# SmartCart Customer Segmentation

An interactive Streamlit app that groups customers by demographics and buying behaviour, and assigns new customers to a group.

**Live app:** https://smartcardcustomersegmentation-hdeyt5snsijrbdzxswv8c2.streamlit.app/

## Features

- **Analytics dashboard:** filter by segment, education and age; view key metrics, charts and a 3D PCA plot; read segment profiles and marketing ideas; download the filtered data.
- **New customer prediction:** enter a customer's details to get their group, a marketing idea and a comparison with the group average.

## Dataset

`smartcart_customers.csv` has 2,240 rows and 22 columns. After cleaning, 2,236 customers remain.

## Method

1. Fill missing income values with the median.
2. Create age, customer tenure, total spending and total children features.
3. Remove outliers (age 90 or above, income 600,000 or above).
4. One-hot encode education and living status (18 features in total).
5. Standardise the features.
6. Reduce to 3 principal components (about 45% of the variance).
7. Cluster into 4 groups, using the Elbow method and Silhouette score as guides.

Two clustering algorithms are used:

| Where | Algorithm | Labels |
|---|---|---|
| Dashboard | Agglomerative (Ward) | Segment 1–4 |
| Prediction | K-Means | Group A–D |

The two sets of labels are separate. For example, Group D is not the same as Segment 4.

## Segments

| Segment | Profile | Average spending | Campaign response |
|---|---|---|---|
| 1 | Lower spenders, mostly with a partner | 222 | 8% |
| 2 | Higher spenders, mostly with a partner | 1,237 | 17% |
| 3 | Lower spenders, mostly living alone | 166 | 14% |
| 4 | Higher spenders, mostly living alone | 1,190 | 32% |

## Tech stack

Python, Streamlit, pandas, scikit-learn, Plotly

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit application and model pipeline |
| `smartcart_customers.csv` | Customer dataset |
| `requirements.txt` | Python dependencies |
