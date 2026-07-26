import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

st.set_page_config(page_title="Vancouver Neighborhood Business Explorer", layout="wide")

st.title("Vancouver Neighborhood Business Similarity Explorer")
st.write(
    "Which Vancouver neighborhoods look similar based on the mix of business "
    "types present in them? Adjust K in the sidebar to re-cluster live."
)

# B1: unit of analysis is localarea. For each area, we calculate what % of its
# businesses belong to each businesstype category.
# Areas with very few businesses are removed (less than 50) because their
# percentages are not reliable. Just one business can change the numbers a lot.
MIN_BUSINESS_COUNT = 50


@st.cache_data
def load_data(path="business_licences_clean.csv"):
    return pd.read_csv(path)


@st.cache_data
def build_area_data(df, min_count):
    counts = df["localarea"].value_counts()
    valid_areas = counts[counts >= min_count].index
    df_valid = df[df["localarea"].isin(valid_areas)]

    composition = pd.crosstab(
        df_valid["localarea"], df_valid["businesstype"], normalize="index"
    ) * 100

    area_meta = df_valid.groupby("localarea").agg(
        lat=("lat", "mean"),
        lon=("lon", "mean"),
        business_count=("localarea", "count"),
    )
    # keep area_meta in the same row order as composition
    area_meta = area_meta.loc[composition.index]

    return composition, area_meta


df = load_data()
composition, area_meta = build_area_data(df, MIN_BUSINESS_COUNT)

with st.expander("Look at the composition matrix"):
    st.write(f"{len(composition)} areas (dropped areas with fewer than {MIN_BUSINESS_COUNT} businesses)")
    st.dataframe(composition.round(1))

# B2 interactive K-means 
st.sidebar.header("Clustering")
k = st.sidebar.slider("Number of clusters (K)", min_value=2, max_value=10, value=4)

kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
labels = kmeans.fit_predict(composition.to_numpy())

result = area_meta.copy()
result["localarea"] = composition.index
result["cluster"] = pd.Categorical([str(l) for l in labels])

st.metric("Areas analyzed", len(result))

pca = PCA(n_components=2, random_state=42)
embedding = pca.fit_transform(composition.to_numpy())
result["pc1"] = embedding[:, 0]
result["pc2"] = embedding[:, 1]

pca_tab, map_tab, membership_tab = st.tabs(["PCA scatter", "Map", "Cluster membership"])


# B2: live PCA scatter of areas colored by cluster

with pca_tab:
    st.caption(f"PC1 + PC2 explain {pca.explained_variance_ratio_.sum()*100:.1f}% of the variance in the composition matrix.")
    fig_pca = px.scatter(
        result, x="pc1", y="pc2", color="cluster", text="localarea",
        height=550,
    )
    fig_pca.update_traces(textposition="top center")
    st.plotly_chart(fig_pca, width="stretch")


# B3 geographic visualization
with map_tab:
    fig_map = px.scatter_map(
        result, lat="lat", lon="lon", color="cluster", size="business_count",
        hover_name="localarea", zoom=10, height=550, map_style="carto-positron",
        size_max=40,
    )
    st.plotly_chart(fig_map, width="stretch")


# B4 Cluster membership and interpretation
with membership_tab:
    for c in sorted(result["cluster"].unique(), key=int):
        areas_in_cluster = sorted(result.loc[result["cluster"] == c, "localarea"].tolist())
        st.write(f"**Cluster {c}** ({len(areas_in_cluster)} areas): {', '.join(areas_in_cluster)}")

#mark down　(also written in the report)
#he clustering results seem meaningful. For example, Downtown was always in its own cluster when K = 4, 6, and 8, 
# which suggests that its business type distribution is different from the other areas. 
# This matches the fact that Downtown is the main business and commercial area in Vancouver. 
# Also, Kitsilano, Shaughnessy, and South Cambie stayed in the same cluster for different values of K, 
# showing that they have similar business type distributions. 
# On the other hand, West End moved to different clusters when K changed. 
# This suggests that it has characteristics of both residential and commercial areas. 
# One surprising result was Strathcona. It was grouped with Grandview-Woodland, Marpole, and Mount Pleasant 
# when K = 6, but it became its own cluster when K = 8. Since Strathcona is one of the oldest neighborhoods in Vancouver, 
# it may have a unique business type distribution.