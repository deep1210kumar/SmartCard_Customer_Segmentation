from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="SmartCart Segmentation", page_icon="🛒", layout="wide")

SPEND = {"MntWines": "Wines", "MntFruits": "Fruits", "MntMeatProducts": "Meat",
         "MntFishProducts": "Fish", "MntSweetProducts": "Sweets", "MntGoldProds": "Gold"}
CATS = ["Education", "Living_With"]
EDU = {"Basic": "Undergraduate", "2n Cycle": "Undergraduate", "Graduation": "Graduate",
       "Master": "Postgraduate", "PhD": "Postgraduate"}

@st.cache_resource
def train():
    """Same steps as Smartcard_project.ipynb."""
    df = pd.read_csv(Path(__file__).parent / "smartcart_customers.csv")
    df["Income"] = df["Income"].fillna(df["Income"].median())
    df["Age"] = 2026 - df["Year_Birth"]
    joined = pd.to_datetime(df["Dt_Customer"], dayfirst=True)
    df["Customer_Tenure_Days"] = (joined.max() - joined).dt.days
    df["Total_Spending"] = df[list(SPEND)].sum(axis=1)
    df["Total_Childeren"] = df["Kidhome"] + df["Teenhome"]
    df["Education"] = df["Education"].replace(EDU)
    df["Living_With"] = df["Marital_Status"].map(
        lambda s: "Partner" if s in ("Married", "Together") else "Alone")
    drop = ["ID", "Year_Birth", "Marital_Status", "Kidhome", "Teenhome", "Dt_Customer", *SPEND]
    data = df.drop(columns=drop)
    keep = (data["Age"] < 90) & (data["Income"] < 600000)
    data, df = data[keep], df[keep]

    ohe = OneHotEncoder()
    enc = pd.DataFrame(ohe.fit_transform(data[CATS]).toarray(),
                       columns=ohe.get_feature_names_out(CATS), index=data.index)
    X = pd.concat([data.drop(columns=CATS), enc], axis=1)
    scaler = StandardScaler()
    pca = PCA(n_components=3)
    Z = pca.fit_transform(scaler.fit_transform(X))
    km = KMeans(n_clusters=4, random_state=42).fit(Z)
    agg = AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(Z)

    view = df.copy()
    view[["PC1", "PC2", "PC3"]] = Z
    view["Segment"] = [f"Segment {i + 1}" for i in agg]
    view["KMeans"] = [f"Group {'ABCD'[i]}" for i in km.labels_]
    return view, ohe, scaler, pca, km, list(X.columns)

def describe(part, everyone):
    """Plain-language profile and marketing idea, worked out from the data."""
    high = part["Total_Spending"].mean() > everyone["Total_Spending"].mean()
    responds = part["Response"].mean() > everyone["Response"].mean()
    partner = (part["Living_With"] == "Partner").mean()
    home = "mostly with a partner" if partner > .7 else "mostly living alone" if partner < .3 else "mixed households"
    title = f"{'Higher' if high else 'Lower'} spenders, {home}"
    if high:
        idea = "Offer premium products and loyalty rewards." if responds else "Use personalised recommendations; generic campaigns get less response."
    else:
        idea = "Send targeted offers; this group responds to campaigns." if responds else "Try low-cost bundles and discounts, and keep campaign spend small."
    return title, idea

view, ohe, scaler, pca, km, columns = train()
st.title("SmartCart customer segmentation")
dash, predict = st.tabs(["Analytics dashboard", "Predict a new customer"])

with dash:
    st.caption("Segments here come from Agglomerative clustering, as in the notebook.")
    c1, c2, c3 = st.columns(3)
    segs = c1.multiselect("Segment", sorted(view["Segment"].unique()), sorted(view["Segment"].unique()))
    edu = c2.multiselect("Education", sorted(view["Education"].unique()), sorted(view["Education"].unique()))
    lo, hi = int(view["Age"].min()), int(view["Age"].max())
    ages = c3.slider("Age", lo, hi, (lo, hi))
    f = view[view["Segment"].isin(segs) & view["Education"].isin(edu) & view["Age"].between(*ages)]
    if f.empty:
        st.info("No customers match. Widen the filters.")
    else:
        m = st.columns(4)
        m[0].metric("Customers", f"{len(f):,}")
        m[1].metric("Average income", f"{f['Income'].mean():,.0f}")
        m[2].metric("Average spending", f"{f['Total_Spending'].mean():,.0f}")
        m[3].metric("Campaign response", f"{f['Response'].mean():.1%}")
        order = {"Segment": sorted(view["Segment"].unique())}
        a, b = st.columns(2)
        a.plotly_chart(px.histogram(f, x="Segment", color="Segment", category_orders=order, title="Customers per segment"))
        b.plotly_chart(px.scatter(f, x="Total_Spending", y="Income", color="Segment", category_orders=order, title="Income and spending"))
        spend = f.groupby("Segment")[list(SPEND)].mean().rename(columns=SPEND).reset_index()
        a.plotly_chart(px.bar(spend.melt("Segment", var_name="Product", value_name="Average spend"),
                              x="Product", y="Average spend", color="Segment", barmode="group",
                              category_orders=order, title="What each segment buys"))
        b.plotly_chart(px.scatter_3d(f, x="PC1", y="PC2", z="PC3", color="Segment", category_orders=order,
                                     title="PCA view").update_traces(marker_size=3))
        st.subheader("Segment profiles and marketing ideas")
        for name in sorted(f["Segment"].unique()):
            title, idea = describe(view[view["Segment"] == name], view)
            st.markdown(f"**{name}: {title}.** {idea}")
        cols = ["Age", "Income", "Total_Spending", "Total_Childeren", "Recency", "Response"]
        st.dataframe(f.groupby("Segment")[cols].mean().round(2))
        st.download_button("Download filtered customers", f.to_csv(index=False), "smartcart_segments.csv")

with predict:
    st.caption("New customers are assigned by K-Means. Groups A–D are separate from dashboard Segments 1–4.")
    with st.form("customer"):
        a, b, c = st.columns(3)
        row = {
            "Education": a.selectbox("Education", ["Undergraduate", "Graduate", "Postgraduate"], 1),
            "Living_With": a.selectbox("Lives", ["Alone", "Partner"]),
            "Age": a.number_input("Age", 18, 89, 45),
            "Income": a.number_input("Yearly income", 0, 599999, 50000, step=1000),
            "Total_Childeren": a.number_input("Children and teens at home", 0, 6, 1),
            "Customer_Tenure_Days": a.number_input("Days as a customer", 0, 5000, 350),
            "Recency": a.number_input("Days since last purchase", 0, 365, 49),
        }
        b.markdown("Spending in the last 2 years")
        row["Total_Spending"] = sum(b.number_input(v, 0, 5000, int(view[k].median())) for k, v in SPEND.items())
        for col, label in [("NumDealsPurchases", "Purchases with a deal"), ("NumWebPurchases", "Web purchases"),
                           ("NumCatalogPurchases", "Catalogue purchases"), ("NumStorePurchases", "Store purchases"),
                           ("NumWebVisitsMonth", "Website visits per month")]:
            row[col] = c.number_input(label, 0, 50, int(view[col].median()))
        row["Complain"] = int(c.checkbox("Has complained"))
        row["Response"] = int(c.checkbox("Accepted the last campaign offer"))
        go = st.form_submit_button("Predict group", type="primary")
    if go:
        new = pd.DataFrame([row])
        new[ohe.get_feature_names_out(CATS)] = ohe.transform(new[CATS]).toarray()
        point = pca.transform(scaler.transform(new[columns]))
        group = f"Group {'ABCD'[km.predict(point)[0]]}"
        peers = view[view["KMeans"] == group]
        title, idea = describe(peers, view)
        st.success(f"{group}: {title}")
        st.write(idea)
        compare = pd.DataFrame({"This customer": [row["Income"], row["Total_Spending"], row["Age"]],
                                "Group average": peers[["Income", "Total_Spending", "Age"]].mean().round().values},
                               index=["Income", "Total spending", "Age"])
        st.dataframe(compare)
