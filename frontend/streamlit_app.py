import asyncio
import os
import sys
from io import BytesIO
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="Enterprise Catalog Intelligence",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CATEGORIES = [
    "Electronics_Accessories",
    "Fashion_Travel",
    "Footwear",
    "Furniture",
    "Hardware_HomeImprovement",
    "Home_Kitchen",
]

# --------------------------------------------------
# DESIGN
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background: #f4f7fc;
        color: #243b53;
    }
    [data-testid="stSidebar"] {
        background: #102a43;
    }
    [data-testid="stSidebar"] * {
        color: #ffffff;
    }
    .hero {
        background: linear-gradient(120deg, #102a43, #2563eb);
        padding: 38px 34px;
        border-radius: 18px;
        color: white;
        margin-bottom: 25px;
    }
    .hero h1 {
        color: white;
        font-size: 34px;
        margin-bottom: 10px;
    }
    .hero p {
        color: #e5edff;
        font-size: 16px;
    }
    .section-card {
        background: white;
        padding: 22px;
        border: 1px solid #e5eaf2;
        border-radius: 14px;
        min-height: 130px;
        margin-bottom: 12px;
    }
    .section-card h3 {
        color: #102a43;
        margin-bottom: 8px;
    }
    .muted {
        color: #64748b;
    }
    div[data-testid="stMetric"] {
        background: white;
        padding: 15px;
        border: 1px solid #e5eaf2;
        border-radius: 12px;
    }
    .stButton button {
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# FASTAPI CONNECTION
# --------------------------------------------------

@st.cache_resource
def get_api_app():
    # Streamlit Cloud secrets are made available to the existing
    # backend configuration before importing the FastAPI application.
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)):
                os.environ.setdefault(key, str(value))
    except Exception:
        pass

    from services.api.main import app
    return app


def api_request(method, path, timeout=180, **kwargs):
    async def send_request():
        api_app = get_api_app()
        transport = httpx.ASGITransport(app=api_app)

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://catalog-api",
            timeout=timeout,
        ) as client:
            return await client.request(method, path, **kwargs)

    try:
        return asyncio.run(send_request())
    except RuntimeError as exc:
        if "cannot be called from a running event loop" not in str(exc):
            st.error(f"Unable to complete the backend request: {exc}")
            return None
        st.error("The backend request could not start because an event loop is already running.")
        return None
    except Exception as exc:
        st.error(f"Unable to connect to the application backend: {exc}")
        return None


def get_data(path, params=None):
    response = api_request("GET", path, params=params)
    if response is None:
        return None

    if response.is_success:
        try:
            return response.json()
        except Exception:
            st.error("The backend returned an invalid response.")
            return None

    st.error(f"Backend error ({response.status_code}): {response.text[:1000]}")
    return None


def post_json(path, payload):
    response = api_request("POST", path, json=payload)
    if response is None:
        return None

    if response.is_success:
        return response.json()

    st.error(f"Request failed ({response.status_code}): {response.text[:1000]}")
    return None


def show_data_table(data, empty_message="No records available."):
    if data is None:
        return

    if isinstance(data, dict):
        if not data:
            st.info(empty_message)
            return

        # Display list-valued fields as tables where possible.
        displayed = False
        for key, value in data.items():
            if isinstance(value, list) and value:
                st.subheader(str(key).replace("_", " ").title())
                st.dataframe(pd.json_normalize(value), use_container_width=True)
                displayed = True

        if not displayed:
            st.json(data)

    elif isinstance(data, list):
        if data:
            st.dataframe(pd.json_normalize(data), use_container_width=True)
        else:
            st.info(empty_message)
    else:
        st.write(data)


def metric_value(data, *keys, default=0):
    current = data
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key)
    return default if current is None else current


def show_api_result(data):
    if data is not None:
        st.json(data)


def display_image(image_source, caption=None, width="stretch"):
    try:
        if hasattr(image_source, "getvalue"):
            image_bytes = image_source.getvalue()
        elif isinstance(image_source, (str, Path)):
            image_bytes = Path(image_source).read_bytes()
        elif isinstance(image_source, bytes):
            image_bytes = image_source
        else:
            st.warning("This image format cannot be previewed.")
            return False

        with Image.open(BytesIO(image_bytes)) as source:
            source.load()
            image = source.convert("RGB")

        st.image(image, caption=caption, width=width)
        return True
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        st.warning("This image could not be decoded. Please check the file and try again.")
        return False


def _bulk_metric_value(value):
    if isinstance(value, bool) or value is None:
        return "N/A"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def display_bulk_upload_summary(summary):
    if not isinstance(summary, dict):
        st.error("The bulk upload returned an unexpected response.")
        return

    if not summary.get("success"):
        st.error(summary.get("message") or "Bulk upload could not be processed.")
        return

    batch_id = summary.get("batch_id")
    if batch_id:
        st.caption(f"Batch ID: {batch_id}")

    metric_fields = [
        ("Total Products", "total_products"),
        ("Processed", "processed_products"),
        ("Successful", "successful_rows"),
        ("Failed", "failed_rows"),
        ("Skipped", "skipped_rows"),
    ]
    metric_columns = st.columns(len(metric_fields))
    for column, (label, field) in zip(metric_columns, metric_fields):
        column.metric(label, _bulk_metric_value(summary.get(field)))

    successful = summary.get("successful_rows")
    failed = summary.get("failed_rows")
    skipped = summary.get("skipped_rows")
    if (
        successful == 0
        and failed == 0
        and isinstance(skipped, int)
        and skipped > 0
    ):
        st.info(
            f"All {skipped} products were already in the catalog and were "
            "skipped as duplicates. No existing catalog records were changed."
        )
    elif isinstance(failed, int) and failed > 0:
        st.warning("Bulk processing completed with product-level failures.")
    elif isinstance(successful, int) and successful > 0:
        st.success("Bulk catalog processing completed.")

    results = summary.get("results")
    if not isinstance(results, list) or not results:
        st.info("No product-level results were returned.")
        return

    st.subheader("Product Processing Results")
    for index, result in enumerate(results, start=1):
        if not isinstance(result, dict):
            continue

        product_id = result.get("product_id") or f"Row {index}"
        if result.get("skipped"):
            outcome = "Skipped · Duplicate"
        elif result.get("success"):
            outcome = "Processed"
        else:
            outcome = "Failed"

        with st.expander(f"{product_id} · {outcome}"):
            st.markdown(f"**Outcome:** {outcome}")
            message = result.get("message")
            if message:
                st.caption(str(message))

            detail_fields = [
                ("Database Product ID", "database_product_id"),
                ("Category", "category"),
                ("Decision", "decision"),
                ("Confidence", "confidence"),
                ("Image-title similarity", "image_title_similarity"),
                ("Duplicate score", "duplicate_score"),
                ("Mismatch", "mismatch"),
                ("Taxonomy status", "taxonomy_status"),
                ("Taxonomy margin", "taxonomy_margin"),
            ]
            available_details = [
                (label, result[field])
                for label, field in detail_fields
                if field in result and result[field] is not None
            ]
            for start in range(0, len(available_details), 3):
                columns = st.columns(min(3, len(available_details) - start))
                for column, (label, value) in zip(
                    columns, available_details[start:start + 3]
                ):
                    if label in ("Confidence", "Image-title similarity", "Duplicate score", "Taxonomy margin") and isinstance(value, (int, float)) and not isinstance(value, bool):
                        value = f"{value:.2%}"
                    column.metric(label, str(value))

            review_reasons = result.get("review_reasons")
            if isinstance(review_reasons, list) and review_reasons:
                st.caption("Review reasons: " + ", ".join(map(str, review_reasons)))
            review_reason = result.get("review_reason")
            if review_reason:
                st.caption(f"Review reason: {review_reason}")


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

PAGES = [
    "Home",
    "Seller Portal",
    "Product Intelligence",
    "My Products",
    "Bulk Catalog Upload",
    "Admin Dashboard",
    "Review Queue",
    "Ingestion History",
    "Monitoring",
    "Model Evaluation",
]

with st.sidebar:
    st.markdown("## 🛍️ Enterprise")
    st.markdown("### Catalog Intelligence")
    st.divider()

    page = st.radio(
        "Navigation",
        PAGES,
        label_visibility="collapsed",
        key="page_navigation",
    )

    st.divider()
    st.caption("Multimodal AI · Product Intelligence")


# --------------------------------------------------
# HOME
# --------------------------------------------------

if page == "Home":

    st.html("""
    <style>
    .home-hero {
        padding: 55px 38px;
        border-radius: 20px;
        color: white;
        background:
            radial-gradient(circle at 85% 20%, rgba(45,212,191,.22), transparent 30%),
            linear-gradient(125deg,#102a43,#173f70 60%,#174f75);
        margin-bottom: 35px;
    }
    .home-badge {
        display: inline-block;
        padding: 8px 14px;
        border-radius: 20px;
        background: rgba(255,255,255,.14);
        color: #a7f3d0;
        font-size: 13px;
        margin-bottom: 18px;
    }
    .home-hero h1 {
        color: white;
        font-size: clamp(32px,4vw,48px);
        line-height: 1.15;
        font-weight: 750;
        margin: 0 0 18px;
    }
    .home-hero p {
        color: #d8e5f2;
        font-size: 16px;
        line-height: 1.8;
    }
    .home-panel {
        background: white;
        color: #243b53;
        border-radius: 18px;
        padding: 26px;
        margin-top: 15px;
    }
    .home-panel h3 {
        color: #102a43;
        margin-top: 0;
    }
    .home-panel p {
        color: #64748b;
        font-size: 14px;
        margin-bottom: 18px;
    }
    .home-section-title {
        color: #102a43;
        font-size: 27px;
        font-weight: 750;
        margin: 35px 0 5px;
    }
    .home-section-subtitle {
        color: #64748b;
        margin-bottom: 22px;
    }
    .home-card {
        background: white;
        border: 1px solid #e5eaf2;
        border-radius: 16px;
        padding: 23px;
        min-height: 205px;
        height: 100%;
        margin-bottom: 12px;
    }
    .home-card h4 {
        color: #102a43;
        font-size: 18px;
        margin: 10px 0;
    }
    .home-card p, .home-card li {
        color: #64748b;
        font-size: 14px;
        line-height: 1.7;
    }
    .home-icon {
        font-size: 27px;
    }
    .home-portal {
        min-height: 355px;
    }
    .home-portal ul {
        padding-left: 19px;
    }
    .home-footer {
        background: #102a43;
        color: white;
        text-align: center;
        border-radius: 12px;
        padding: 24px;
        margin-top: 35px;
    }
    .home-footer p {
        color: #bdcfe0;
        margin-bottom: 0;
        font-size: 13px;
    }
    </style>
    """)

    st.html("""
    <section class="home-hero">
        <div class="home-badge">Multimodal AI Platform</div>
        <h1>Intelligent Product<br>Catalog Management</h1>
        <p>
            An AI-powered catalog intelligence platform that understands
            product images and text to classify, validate, enrich and monitor
            e-commerce product listings.
        </p>
        <p>OpenCLIP &bull; PyTorch &bull; FastAPI &bull; FAISS &bull; PostgreSQL</p>
        <div class="home-panel">
            <h3>What the platform does</h3>
            <p><strong>🧠 Multimodal Understanding</strong><br>
            Combines product images and text for intelligent catalog analysis.</p>
            <p><strong>🏷️ Product Classification</strong><br>
            Predicts the appropriate product category using multimodal AI.</p>
            <p><strong>🔍 Catalog Quality</strong><br>
            Detects image-text mismatches and suspicious product listings.</p>
            <p><strong>♻️ Duplicate Detection</strong><br>
            Finds semantically similar products using vector similarity search.</p>
        </div>
    </section>
    <h2 class="home-section-title">Platform Capabilities</h2>
    <p class="home-section-subtitle">
        AI-driven intelligence across the product catalog lifecycle.
    </p>
    """)

    home_metrics = get_data("/metrics")
    if home_metrics:
        dataset = home_metrics.get("dataset", {})
        embeddings = home_metrics.get("embeddings", {})
        predictions = home_metrics.get("prediction_monitoring", {})
        feedback = home_metrics.get("feedback_monitoring", {})
        metric_cols = st.columns(4)
        metric_cols[0].metric("Catalog Products", metric_value(dataset, "total_products"))
        metric_cols[1].metric("Embeddings", metric_value(embeddings, "total_embeddings"))
        metric_cols[2].metric("Recorded Predictions", metric_value(predictions, "total_predictions"))
        metric_cols[3].metric("Human Reviews", metric_value(feedback, "total_reviews"))

    feature_cols = st.columns(4)
    features = [
        ("🧠", "Product Classification",
         "Predict product categories using multimodal image and text representations."),
        ("🔎", "Similarity Search",
         "Retrieve similar catalog products using FAISS-powered vector search."),
        ("⚠️", "Catalog Validation",
         "Identify image-title mismatches, low-confidence predictions and duplicates."),
        ("👤", "Human Review",
         "Route suspicious products to a human review workflow before catalog approval."),
    ]

    for col, (symbol, heading, description) in zip(feature_cols, features):
        with col:
            st.html(f"""
            <div class="home-card">
                <div class="home-icon">{symbol}</div>
                <h4>{heading}</h4>
                <p>{description}</p>
            </div>
            """)

    st.html("""
    <h2 class="home-section-title">Platform Portals</h2>
    <p class="home-section-subtitle">
        Different workflows for product creation, AI analysis and catalog governance.
    </p>
    """)

    portal_cols = st.columns(3)

    portals = [
        {
            "badge": "SELLER",
            "title": "Seller Portal",
            "description": "Create and manage product listings while using AI to enrich and validate catalog data.",
            "items": [
                "Upload product images",
                "Add product information",
                "AI category prediction",
                "Catalog quality checks",
                "Submit products for review",
            ],
            "button": "Open Seller Portal",
            "target": "Seller Portal",
        },
        {
            "badge": "AI ANALYSIS",
            "title": "Product Intelligence",
            "description": "Analyze existing or newly uploaded products using the multimodal AI pipeline.",
            "items": [
                "Multimodal classification",
                "Image-text validation",
                "Duplicate detection",
                "Similar product retrieval",
                "Review recommendation",
            ],
            "button": "Open Product Intelligence",
            "target": "Product Intelligence",
        },
        {
            "badge": "GOVERNANCE",
            "title": "Admin Dashboard",
            "description": "Monitor catalog quality and process products requiring human validation.",
            "items": [
                "Review queue",
                "Approve products",
                "Reject and correct products",
                "Review feedback",
                "Catalog analytics",
            ],
            "button": "Open Admin Dashboard",
            "target": "Admin Dashboard",
        },
    ]

    def navigate_home_portal(target):
        st.session_state["page_navigation"] = target

    for col, portal in zip(portal_cols, portals):
        with col:
            items_html = "".join(
                f"<li>{item}</li>" for item in portal["items"]
            )
            st.html(f"""
            <div class="home-card home-portal">
                <span class="home-badge">{portal['badge']}</span>
                <h4>{portal['title']}</h4>
                <p>{portal['description']}</p>
                <ul>{items_html}</ul>
            </div>
            """)
            st.button(
                portal["button"],
                key=f"home_{portal['target']}",
                use_container_width=True,
                on_click=navigate_home_portal,
                args=(portal["target"],),
            )

    st.html("""
    <div class="home-footer">
        <strong>Enterprise Catalog Intelligence Platform</strong>
        <p>Multimodal AI &bull; Product Intelligence &bull; Catalog Quality</p>
        <p>OpenCLIP &bull; PyTorch &bull; FastAPI &bull; FAISS &bull; PostgreSQL</p>
    </div>
    """)

elif page == "Seller Portal":

    st.html("""
    <style>
    .seller-hero {
        padding: 38px;
        border-radius: 18px;
        color: white;
        background: linear-gradient(120deg, #172d59, #3157d5);
        margin-bottom: 25px;
    }
    .seller-hero h1 {
        color: white;
        font-size: 34px;
        font-weight: 750;
        margin-bottom: 10px;
    }
    .seller-hero p {
        color: #e1eaff;
        font-size: 15px;
        margin-bottom: 0;
    }
    .seller-card {
        background: white;
        border: 1px solid #e7ebf2;
        border-radius: 15px;
        padding: 22px;
        min-height: 155px;
    }
    .seller-card h3 {
        color: #18243a;
        font-size: 19px;
    }
    .seller-card p {
        color: #718096;
        font-size: 14px;
    }
    .seller-step {
        background: #f4f6fb;
        border: 1px solid #e7ebf2;
        padding: 15px;
        border-radius: 12px;
        text-align: center;
        color: #18243a;
        font-weight: 600;
    }
    </style>
    """)

    if "seller_workspace" not in st.session_state:
        st.session_state["seller_workspace"] = "Overview"

    if "seller_ai_result" not in st.session_state:
        st.session_state["seller_ai_result"] = None

    def seller_open_workspace(name):
        st.session_state["seller_workspace"] = name

    workspace = st.session_state["seller_workspace"]

    if workspace != "Overview":
        if st.button("← Back to Seller Workspace"):
            st.session_state["seller_workspace"] = "Overview"
            st.rerun()

    if workspace == "Overview":

        st.html("""
        <div class="seller-hero">
            <h1>Product Catalog Workspace</h1>
            <p>Create, analyze and manage your product listings using AI-powered catalog intelligence.</p>
        </div>
        """)

        products_data = get_data("/seller/products")
        product_items = (
            products_data.get("items", [])
            if isinstance(products_data, dict)
            else []
        )

        pending_count = sum(
            1 for item in product_items
            if item.get("workflow_status") == "Pending Review"
        )
        approved_count = sum(
            1 for item in product_items
            if item.get("workflow_status") == "Approved"
        )

        st.subheader("Workspace Overview")

        metric_cols = st.columns(3)
        metric_cols[0].metric("My Products", len(product_items))
        metric_cols[1].metric("Pending Review", pending_count)
        metric_cols[2].metric("Approved Products", approved_count)

        st.subheader("Seller Workspace")

        card_cols = st.columns(3)

        cards = [
            ("➕ Add Product", "Submit a product image and title for AI-powered analysis.", "Add Product"),
            ("📦 My Products", "View submitted products, AI categories and review status.", "My Products"),
            ("📤 Bulk Catalog Upload", "Upload a CSV catalog and its associated product images.", "Bulk Upload"),
        ]

        for col, (heading, description, target) in zip(card_cols, cards):
            with col:
                st.markdown(
                    f"""
                    <div class="seller-card">
                        <h3>{heading}</h3>
                        <p>{description}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(
                    f"Open {target}",
                    key=f"seller_open_{target}",
                    use_container_width=True,
                ):
                    seller_open_workspace(target)
                    st.rerun()

        st.subheader("Seller Workflow")

        steps = st.columns(4)
        workflow_steps = [
            "1. Product Submission",
            "2. AI Analysis",
            "3. Human Review",
            "4. Catalog Ready",
        ]

        for col, step in zip(steps, workflow_steps):
            with col:
                st.markdown(
                    f'<div class="seller-step">{step}</div>',
                    unsafe_allow_html=True,
                )

    elif workspace == "Add Product":

        st.title("Add Product")
        st.write(
            "Upload a product image and enter its title to run "
            "multimodal AI analysis before submitting it to the catalog."
        )

        uploaded_image = st.file_uploader(
            "Product Image",
            type=["jpg", "jpeg", "png", "webp"],
            key="seller_product_image",
        )

        if uploaded_image:
            display_image(
                uploaded_image,
                caption="Product Image Preview",
                width=280,
            )

        product_title = st.text_input(
            "Product Title",
            placeholder="Enter product title",
            key="seller_product_title",
        )

        brand = st.text_input(
            "Brand",
            placeholder="Enter brand name (optional)",
            key="seller_product_brand",
        )

        description = st.text_area(
            "Product Description",
            placeholder="Enter product description (optional)",
            key="seller_product_description",
        )

        if st.button("Analyse Product", type="primary"):

            if uploaded_image is None:
                st.warning("Please upload a product image.")
            elif not product_title.strip():
                st.warning("Please enter a product title.")
            else:
                with st.spinner("Running multimodal AI analysis..."):
                    response = api_request(
                        "POST",
                        "/predict",
                        files={
                            "image": (
                                uploaded_image.name,
                                uploaded_image.getvalue(),
                                uploaded_image.type or "application/octet-stream",
                            )
                        },
                        data={
                            "title": product_title.strip(),
                            "enqueue_review": "false",
                        },
                    )

                if response is not None:
                    if response.is_success:
                        st.session_state["seller_ai_result"] = response.json()
                        st.success("AI analysis completed.")
                    else:
                        st.error(
                            f"Analysis failed ({response.status_code}): "
                            f"{response.text[:1200]}"
                        )

        result = st.session_state.get("seller_ai_result")

        if result:

            st.divider()
            st.subheader("AI Analysis Results")
            analyzed_image_name = result.get("image_name")
            analyzed_image_path = (
                PROJECT_ROOT / "uploads" / Path(str(analyzed_image_name)).name
                if analyzed_image_name
                else None
            )
            if analyzed_image_path and analyzed_image_path.is_file():
                display_image(
                    analyzed_image_path,
                    caption="Image analyzed by the model",
                    width=280,
                )
            elif uploaded_image:
                display_image(
                    uploaded_image,
                    caption="Image analyzed by the model",
                    width=280,
                )
            else:
                st.info("The analyzed image is not available for preview.")

            metric_cols = st.columns(3)

            confidence = result.get("confidence")
            confidence_text = (
                f"{confidence:.2%}"
                if isinstance(confidence, (int, float))
                else str(confidence or "N/A")
            )

            metric_cols[0].metric(
                "Predicted Category",
                str(result.get("category", "N/A")),
            )
            metric_cols[1].metric("Confidence", confidence_text)
            metric_cols[2].metric(
                "Decision",
                str(result.get("decision", "N/A")),
            )

            st.subheader("Catalog Validation")

            validation_cols = st.columns(2)

            with validation_cols[0]:
                st.write(
                    "**Image-title similarity:**",
                    result.get("image_title_similarity", "N/A"),
                )
                st.write(
                    "**Duplicate score:**",
                    result.get("duplicate_score", "N/A"),
                )
                st.write(
                    "**Taxonomy status:**",
                    result.get("taxonomy_status", "N/A"),
                )

            with validation_cols[1]:
                st.write(
                    "**Image-title mismatch:**",
                    result.get("mismatch", "N/A"),
                )
                st.write(
                    "**Taxonomy support:**",
                    result.get("taxonomy_support", "N/A"),
                )
                st.write(
                    "**Taxonomy margin:**",
                    result.get("taxonomy_margin", "N/A"),
                )

            if result.get("review_reasons"):
                st.warning(
                    "Review reasons: "
                    + ", ".join(map(str, result["review_reasons"]))
                )

            st.divider()
            st.subheader("Submit to Catalog")

            st.caption(
                "Review the AI results before saving this product."
            )

            if st.button(
                "Submit Product to Catalog",
                type="primary",
                key="seller_submit_product",
            ):

                payload = {
                    "title": product_title.strip(),
                    "brand": brand.strip() or None,
                    "description": description.strip() or None,
                    "image_name": result.get("image_name") or uploaded_image.name,
                    "category": result.get("category"),
                    "confidence": result.get("confidence"),
                    "image_title_similarity": result.get(
                        "image_title_similarity", 0.0
                    ),
                    "mismatch": bool(result.get("mismatch", False)),
                    "duplicate_score": result.get("duplicate_score", 0.0),
                    "taxonomy_status": result.get("taxonomy_status"),
                    "taxonomy_margin": result.get("taxonomy_margin"),
                    "model_version": result.get(
                        "model_version",
                        "multimodal_classifier_v1",
                    ),
                }

                if not payload["category"] or payload["confidence"] is None:
                    st.error(
                        "The AI response is missing required product fields."
                    )
                else:
                    saved = post_json("/seller/products", payload)

                    if saved is not None:
                        st.success("Product submitted successfully.")
                        st.session_state["seller_ai_result"] = None
                        st.session_state.pop("seller_product_image", None)
                        st.session_state.pop("seller_product_title", None)
                        st.session_state.pop("seller_product_brand", None)
                        st.session_state.pop("seller_product_description", None)
                        st.rerun()

    elif workspace == "My Products":

        st.title("My Products")
        st.write("Products submitted to the catalog and their review status.")

        if st.button("Refresh Products"):
            st.rerun()

        data = get_data("/seller/products")

        if isinstance(data, dict):

            items = data.get("items", [])

            if items:

                pending = sum(
                    1 for item in items
                    if item.get("workflow_status") == "Pending Review"
                )
                approved = sum(
                    1 for item in items
                    if item.get("workflow_status") == "Approved"
                )

                metric_cols = st.columns(3)
                metric_cols[0].metric("Total Products", len(items))
                metric_cols[1].metric("Pending Review", pending)
                metric_cols[2].metric("Approved", approved)

                display_rows = []

                for item in items:
                    display_rows.append({
                        "Product": item.get("title"),
                        "Brand": item.get("brand"),
                        "AI Category": item.get("category"),
                        "Confidence": (
                            f'{item["confidence"]:.2%}'
                            if isinstance(item.get("confidence"), (int, float))
                            else "N/A"
                        ),
                        "Review Status": item.get("workflow_status"),
                        "Review Reason": item.get("review_reason"),
                        "Corrected Category": item.get("corrected_category"),
                        "Review Feedback": item.get("review_feedback"),
                    })

                st.dataframe(
                    pd.DataFrame(display_rows),
                    use_container_width=True,
                    hide_index=True,
                )

            else:
                st.info("No products have been submitted yet.")

        elif data is not None:
            show_data_table(data)

    elif workspace == "Bulk Upload":

        st.title("Bulk Catalog Upload")
        st.write(
            "Upload a CSV catalog and all product images referenced "
            "by the CSV file."
        )

        st.info(
            "CSV columns required: product_id, title, brand, image. "
            "The image column must contain the exact uploaded image filenames."
        )

        catalog_file = st.file_uploader(
            "Catalog CSV",
            type=["csv"],
            key="seller_bulk_catalog",
        )

        image_files = st.file_uploader(
            "Product Images",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key="seller_bulk_images",
        )

        if catalog_file:
            st.caption(f"Catalog: {catalog_file.name}")

        if image_files:
            st.caption(f"Images selected: {len(image_files)}")
            with st.expander(f"Preview uploaded images ({len(image_files)})"):
                for start in range(0, len(image_files), 3):
                    image_columns = st.columns(3)
                    for column, image_file in zip(
                        image_columns, image_files[start:start + 3]
                    ):
                        with column:
                            display_image(
                                image_file,
                                caption=image_file.name,
                                width="stretch",
                            )

        if st.button(
            "Upload Catalog",
            type="primary",
            key="seller_bulk_submit",
        ):

            if catalog_file is None:
                st.warning("Please select a CSV catalog.")
            elif not image_files:
                st.warning("Please select the product images.")
            else:

                files = {
                    "catalog": (
                        catalog_file.name,
                        catalog_file.getvalue(),
                        catalog_file.type or "text/csv",
                    )
                }

                files_list = [
                    (
                        "images",
                        (
                            image.name,
                            image.getvalue(),
                            image.type or "application/octet-stream",
                        ),
                    )
                    for image in image_files
                ]

                with st.spinner("Processing catalog and product images..."):
                    response = api_request(
                        "POST",
                        "/seller/bulk-products",
                        files=[
                            *files.items(),
                            *files_list,
                        ],
                    )

                if response is not None:
                    if response.is_success:
                        try:
                            display_bulk_upload_summary(response.json())
                        except ValueError:
                            st.error("The bulk upload returned an invalid response.")

                    else:
                        st.error(
                            f"Upload failed ({response.status_code}): "
                            f"{response.text[:1500]}"
                        )

# PRODUCT INTELLIGENCE
# --------------------------------------------------

elif page == "Product Intelligence":

    st.title("Product Intelligence")
    st.write(
        "Analyse products using multimodal AI, catalog validation, "
        "duplicate detection and similar-product retrieval."
    )

    analysis_tab, search_tab = st.tabs(["AI Analysis", "Catalogue Search"])

    with analysis_tab:
        uploaded_image = st.file_uploader(
            "Upload Product Image",
            type=["jpg", "jpeg", "png", "webp"],
            key="intelligence_image",
        )

        if uploaded_image:
            display_image(
                uploaded_image,
                caption="Uploaded Product",
                width=300,
            )

        product_title = st.text_input(
            "Product Title",
            placeholder="Enter the product title",
            key="intelligence_title",
        )

        enqueue_review = st.checkbox(
            "Add this prediction to the human review queue",
            value=False,
            key="intelligence_enqueue_review",
        )

        if st.button("Analyse Product", type="primary", key="intelligence_analyse"):
            if uploaded_image is None:
                st.warning("Please upload a product image.")
            elif not product_title.strip():
                st.warning("Please enter a product title.")
            else:
                st.session_state["latest_prediction"] = None
                st.session_state["duplicate_results"] = None

                with st.status("Running multimodal product analysis...", expanded=True) as status:
                    response = api_request(
                        "POST",
                        "/predict",
                        timeout=300,
                        files={
                            "image": (
                                uploaded_image.name,
                                uploaded_image.getvalue(),
                                uploaded_image.type or "application/octet-stream",
                            )
                        },
                        data={
                            "title": product_title.strip(),
                            "enqueue_review": str(enqueue_review).lower(),
                        },
                    )

                    if response is not None and response.is_success:
                        result = response.json()
                        st.session_state["latest_prediction"] = result
                        status.update(
                            label="AI analysis completed",
                            state="complete",
                            expanded=False,
                        )

                        predicted_category = result.get("category")
                        if predicted_category:
                            status.update(label="Retrieving similar catalog products...")
                            matches = post_json(
                                "/find-duplicates",
                                {
                                    "query": product_title.strip(),
                                    "category": predicted_category,
                                    "top_k": 5,
                                },
                            )
                            if matches is not None:
                                st.session_state["duplicate_results"] = matches.get("results", [])
                            status.update(
                                label="Analysis and catalog search completed",
                                state="complete",
                                expanded=False,
                            )
                    elif response is not None:
                        status.update(
                            label=f"Analysis failed ({response.status_code})",
                            state="error",
                            expanded=False,
                        )
                        st.error(response.text[:1500])
                    else:
                        status.update(
                            label="Backend analysis could not be completed",
                            state="error",
                            expanded=False,
                        )

        result = st.session_state.get("latest_prediction")

        if result:
            st.divider()
            st.subheader("AI Analysis Results")
            analyzed_image_name = result.get("image_name")
            analyzed_image_path = (
                PROJECT_ROOT / "uploads" / Path(str(analyzed_image_name)).name
                if analyzed_image_name
                else None
            )
            if analyzed_image_path and analyzed_image_path.is_file():
                display_image(
                    analyzed_image_path,
                    caption="Image analyzed by the model",
                    width=300,
                )
            elif uploaded_image:
                display_image(
                    uploaded_image,
                    caption="Image analyzed by the model",
                    width=300,
                )
            else:
                st.info("The analyzed image is not available for preview.")

            col1, col2, col3 = st.columns(3)
            col1.metric("Predicted Category", str(result.get("category", "N/A")))
            confidence = result.get("confidence")
            col2.metric(
                "Confidence",
                f"{confidence:.2%}" if isinstance(confidence, (int, float)) else str(confidence or "N/A"),
            )
            col3.metric("Decision", str(result.get("decision", "N/A")))

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Catalog Validation")
                st.write("**Taxonomy status:**", result.get("taxonomy_status", "N/A"))
                st.write("**Image-title mismatch:**", result.get("mismatch", "N/A"))
                st.write("**Image-title similarity:**", result.get("image_title_similarity", "N/A"))
            with col2:
                st.markdown("#### Quality Signals")
                st.write("**Duplicate score:**", result.get("duplicate_score", "N/A"))
                st.write("**Taxonomy support:**", result.get("taxonomy_support", "N/A"))
                st.write("**Taxonomy margin:**", result.get("taxonomy_margin", "N/A"))
                st.write("**Best alternative category:**", result.get("best_alternative_category", "N/A"))

            reasons = result.get("review_reasons")
            if reasons:
                st.markdown("#### Review Reasons")
                if isinstance(reasons, list):
                    for reason in reasons:
                        st.warning(str(reason))
                else:
                    st.warning(str(reasons))

            probabilities = result.get("probabilities")
            if isinstance(probabilities, dict) and probabilities:
                probability_df = pd.DataFrame(
                    list(probabilities.items()),
                    columns=["Category", "Probability"],
                )
            elif isinstance(probabilities, list) and probabilities:
                probability_df = pd.DataFrame({
                    "Category": CATEGORIES,
                    "Probability": probabilities[:len(CATEGORIES)],
                })
            else:
                probability_df = None

            if probability_df is not None:
                st.markdown("#### Category Probabilities")
                probability_df = probability_df.sort_values("Probability", ascending=False)
                st.dataframe(
                    probability_df,
                    use_container_width=True,
                    hide_index=True,
                )

            st.divider()
            st.subheader("Similar Products")
            st.caption("Matches are retrieved with CLIP text embeddings and FAISS.")

            duplicate_results = st.session_state.get("duplicate_results")
            if duplicate_results:
                for start in range(0, len(duplicate_results), 3):
                    cards = st.columns(3)
                    for card, item in zip(cards, duplicate_results[start:start + 3]):
                        with card:
                            filename = Path(str(item.get("image", ""))).name
                            image_candidates = [
                                PROJECT_ROOT / "uploads" / filename,
                                PROJECT_ROOT / "data" / "raw" / "abo-images-small"
                                / "images" / "small" / (filename[:2] if filename else "")
                                / filename,
                            ]
                            image_path = next(
                                (path for path in image_candidates if filename and path.is_file()),
                                None,
                            )
                            if image_path:
                                display_image(image_path, width="stretch")
                            else:
                                st.info("Product image unavailable.")
                            st.markdown(f"**{item.get('title', 'Untitled product')}**")
                            st.caption(f"Category: {item.get('category', 'N/A')}")
                            similarity = item.get("similarity")
                            st.metric(
                                "Similarity",
                                f"{similarity:.2%}" if isinstance(similarity, (int, float)) else str(similarity or "N/A"),
                            )
                            st.caption(f"Item ID: {item.get('item_id', 'N/A')}")
            elif duplicate_results == []:
                st.info("No similar products were found in this category.")
            else:
                st.info("Similar-product results are not available.")

    with search_tab:
        st.subheader("Independent Catalogue Search")
        query = st.text_input(
            "Search Query",
            placeholder="Describe a product or paste a title",
            key="intelligence_search_query",
        )
        selected_category = st.selectbox(
            "Category Filter",
            ["All Categories"] + CATEGORIES,
            key="intelligence_search_category",
        )
        top_k = st.slider("Number of Results", 1, 20, 5, key="intelligence_search_limit")

        if st.button("Find Similar Products", type="primary", key="intelligence_search"):
            if not query.strip():
                st.warning("Please enter a search query.")
            else:
                matches = post_json(
                    "/find-duplicates",
                    {
                        "query": query.strip(),
                        "category": None if selected_category == "All Categories" else selected_category,
                        "top_k": top_k,
                    },
                )
                if matches is not None:
                    st.session_state["intelligence_manual_search"] = matches.get("results", [])

        manual_results = st.session_state.get("intelligence_manual_search")
        if manual_results:
            st.dataframe(
                pd.DataFrame(manual_results),
                use_container_width=True,
                hide_index=True,
            )
        elif manual_results == []:
            st.info("No matching catalogue products were found.")


# MY PRODUCTS
# --------------------------------------------------

elif page == "My Products":

    st.title("My Products")
    st.write("View products available through the seller products API.")

    if st.button("Refresh Products"):
        st.rerun()

    products = get_data("/seller/products")

    if products is not None:
        items = products.get("items", []) if isinstance(products, dict) else products
        if not items:
            st.info("No products have been submitted yet.")
        else:
            search = st.text_input("Search products", placeholder="Title, brand or category")
            status_options = sorted({
                str(item.get("workflow_status") or "Not Reviewed")
                for item in items
            })
            status_filter = st.selectbox("Review status", ["All"] + status_options)

            filtered = []
            query = search.strip().lower()
            for item in items:
                searchable = " ".join([
                    str(item.get("title") or ""),
                    str(item.get("brand") or ""),
                    str(item.get("category") or ""),
                ]).lower()
                if query and query not in searchable:
                    continue
                if status_filter != "All" and str(item.get("workflow_status") or "Not Reviewed") != status_filter:
                    continue
                filtered.append(item)

            col1, col2, col3 = st.columns(3)
            col1.metric("Visible Products", len(filtered))
            col2.metric(
                "Pending Review",
                sum(1 for item in filtered if item.get("workflow_status") == "Pending Review"),
            )
            col3.metric(
                "Approved",
                sum(1 for item in filtered if item.get("workflow_status") == "Approved"),
            )

            if not filtered:
                st.info("No products match the selected search and status filters.")
            else:
                display_rows = []
                for item in filtered:
                    confidence = item.get("confidence")
                    display_rows.append({
                        "Product": item.get("title"),
                        "Brand": item.get("brand"),
                        "Predicted Category": item.get("category"),
                        "Confidence": f"{confidence:.2%}" if isinstance(confidence, (int, float)) else "N/A",
                        "Review Status": item.get("workflow_status") or "Not Reviewed",
                        "Item ID": item.get("item_id"),
                    })
                st.dataframe(
                    pd.DataFrame(display_rows),
                    use_container_width=True,
                    hide_index=True,
                )


# --------------------------------------------------
# BULK CATALOG UPLOAD
# --------------------------------------------------

elif page == "Bulk Catalog Upload":

    st.title("Bulk Catalog Upload")
    st.write("Upload a catalog CSV and the image files referenced by its image column.")

    catalog_file = st.file_uploader(
        "Catalog CSV",
        type=["csv"],
        key="standalone_bulk_catalog",
    )
    image_files = st.file_uploader(
        "Product Images",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="standalone_bulk_images",
    )

    if catalog_file:
        st.info(f"Selected file: {catalog_file.name}")
        st.write(f"File size: {catalog_file.size:,} bytes")
    if image_files:
        st.caption(f"Images selected: {len(image_files)}")
        with st.expander(f"Preview uploaded images ({len(image_files)})"):
            for start in range(0, len(image_files), 3):
                image_columns = st.columns(3)
                for column, image_file in zip(
                    image_columns, image_files[start:start + 3]
                ):
                    with column:
                        display_image(
                            image_file,
                            caption=image_file.name,
                            width="stretch",
                        )

    if st.button("Upload Catalog", type="primary"):
        if catalog_file is None:
            st.warning("Please select a catalog file.")
        elif not image_files:
            st.warning("Please select the product image files.")
        else:
            with st.spinner("Submitting catalog for ingestion..."):
                response = api_request(
                    "POST",
                    "/seller/bulk-products",
                    files=[
                        (
                            "catalog",
                            (
                                catalog_file.name,
                                catalog_file.getvalue(),
                                catalog_file.type or "text/csv",
                            ),
                        ),
                        *[
                            (
                                "images",
                                (
                                    image.name,
                                    image.getvalue(),
                                    image.type or "application/octet-stream",
                                ),
                            )
                            for image in image_files
                        ],
                    ],
                )

            if response is not None:
                if response.is_success:
                    try:
                        display_bulk_upload_summary(response.json())
                    except ValueError:
                        st.error("The bulk upload returned an invalid response.")
                else:
                    st.error(
                        f"Upload failed ({response.status_code}): "
                        f"{response.text[:1500]}"
                    )


# --------------------------------------------------
# ADMIN DASHBOARD
# --------------------------------------------------

elif page == "Admin Dashboard":

    st.title("Admin Dashboard")
    st.write("Catalog intelligence platform overview and operational metrics.")

    health = get_data("/health")
    if health:
        status = str(health.get("status", "unknown")).upper()
        st.success(f"API status: {status}")

    metrics = get_data("/metrics")

    if metrics:
        dataset = metrics.get("dataset", {})
        embeddings = metrics.get("embeddings", {})
        predictions = metrics.get("prediction_monitoring", {})
        feedback = metrics.get("feedback_monitoring", {})

        st.subheader("Catalog Overview")
        cols = st.columns(4)

        cols[0].metric(
            "Total Products",
            metric_value(dataset, "total_products"),
        )
        cols[1].metric(
            "Categories",
            len(dataset.get("categories", {})) if isinstance(dataset.get("categories"), dict) else dataset.get("categories", 0),
        )
        cols[2].metric(
            "Total Embeddings",
            metric_value(embeddings, "total_embeddings"),
        )
        cols[3].metric(
            "Embedding Dimension",
            metric_value(embeddings, "dimension"),
        )

        st.subheader("Prediction Monitoring")
        cols = st.columns(3)

        cols[0].metric(
            "Total Predictions",
            metric_value(predictions, "total_predictions"),
        )

        avg_confidence = metric_value(
            predictions, "average_confidence", default=None
        )
        cols[1].metric(
            "Average Confidence",
            f"{avg_confidence:.2%}"
            if isinstance(avg_confidence, (int, float))
            else "N/A",
        )

        cols[2].metric(
            "Low Confidence Predictions",
            metric_value(predictions, "low_confidence_predictions"),
        )

        st.subheader("Human Feedback")
        cols = st.columns(4)

        cols[0].metric(
            "Total Reviews",
            metric_value(feedback, "total_reviews"),
        )
        cols[1].metric(
            "Approved",
            metric_value(feedback, "approved_reviews"),
        )
        cols[2].metric(
            "Rejected",
            metric_value(feedback, "rejected_reviews"),
        )
        cols[3].metric(
            "Corrected",
            metric_value(feedback, "corrected_reviews"),
        )

        with st.expander("Full Metrics Response"):
            st.json(metrics)

    charts = get_data("/dashboard-charts")
    if charts:
        st.subheader("Catalog Analytics")

        category_counts = charts.get("categories", {})
        if isinstance(category_counts, dict) and category_counts:
            st.markdown("#### Products by Category")
            category_df = pd.DataFrame(
                list(category_counts.items()),
                columns=["Category", "Products"],
            ).set_index("Category")
            st.bar_chart(category_df)

        reasons = charts.get("reasons", [])
        if reasons:
            st.markdown("#### Review Reasons")
            st.dataframe(
                pd.json_normalize(reasons),
                use_container_width=True,
            )


# --------------------------------------------------
# REVIEW QUEUE
# --------------------------------------------------

elif page == "Review Queue":

    st.title("Human Review Queue")
    st.write(
        "Review pending product submissions and approve or reject "
        "AI-assisted catalog decisions."
    )

    queue = get_data("/review-queue")

    if queue is not None:
        st.metric(
            "Pending Review Items",
            queue.get("total_items", 0)
            if isinstance(queue, dict)
            else len(queue) if isinstance(queue, list) else 0,
        )

        items = queue.get("items", []) if isinstance(queue, dict) else queue

        if not items:
            st.info("There are no pending review items.")
        else:
            for item in items:
                if not isinstance(item, dict):
                    continue

                item_id = item.get("id", item.get("item_id"))
                title = item.get("title", item.get("product_title", "Product"))
                category = item.get("predicted_category", item.get("category", "N/A"))

                with st.expander(f"{title} · {category} · ID: {item_id}"):

                    review_id = item.get("id", "N/A")
                    seller_item_id = item.get("item_id", "N/A")
                    image_name = item.get("image_name") or "Unavailable"
                    confidence = item.get("confidence")
                    mismatch_score = item.get("mismatch_score")
                    duplicate_score = item.get("duplicate_score")
                    reason_text = item.get("reason") or "No review reason provided."
                    status = item.get("status") or "Unknown"
                    submitted_at = item.get("created_at") or "Unavailable"

                    st.markdown(f"### {title}")
                    st.markdown(f"**Predicted category:** {category}")
                    st.caption(
                        f"Review ID: {review_id}  ·  Seller item ID: {seller_item_id}"
                    )

                    score_cols = st.columns(3)
                    score_cols[0].metric(
                        "Prediction Confidence",
                        f"{confidence:.2%}"
                        if isinstance(confidence, (int, float))
                        and not isinstance(confidence, bool)
                        else "N/A",
                    )
                    score_cols[1].metric(
                        "Mismatch Score",
                        f"{mismatch_score:.2%}"
                        if isinstance(mismatch_score, (int, float))
                        and not isinstance(mismatch_score, bool)
                        else "N/A",
                    )
                    score_cols[2].metric(
                        "Duplicate Score",
                        f"{duplicate_score:.2%}"
                        if isinstance(duplicate_score, (int, float))
                        and not isinstance(duplicate_score, bool)
                        else "N/A",
                    )

                    detail_cols = st.columns(2)
                    detail_cols[0].caption(f"Image filename: {image_name}")
                    detail_cols[1].caption(f"Submitted: {submitted_at}")
                    status_label = str(status).replace("_", " ").upper()
                    st.markdown(f"**Current status:** `{status_label}`")
                    st.info(f"**Review reason:** {reason_text}")

                    if item_id is None:
                        st.warning(
                            "This record has no visible review ID, "
                            "so review actions are unavailable."
                        )
                        continue

                    col1, col2 = st.columns(2)

                    with col1:
                        if st.button(
                            "Approve",
                            key=f"approve_{item_id}",
                            type="primary",
                            use_container_width=True,
                        ):
                            response = api_request(
                                "PUT",
                                f"/review-queue/{item_id}/approve",
                            )

                            if response is not None:
                                if response.is_success:
                                    st.success("Review item approved.")
                                    st.rerun()
                                else:
                                    st.error(
                                        f"Approval failed: {response.text[:1000]}"
                                    )

                    with col2:
                        with st.form(key=f"reject_form_{item_id}"):
                            reason = st.selectbox(
                                "Rejection Reason",
                                [
                                    "incorrect_ai_category",
                                    "image_title_mismatch",
                                    "duplicate_product",
                                    "invalid_listing",
                                ],
                                key=f"reason_{item_id}",
                            )

                            corrected_category = st.selectbox(
                                "Corrected Category (if applicable)",
                                ["Not specified"] + CATEGORIES,
                                key=f"category_{item_id}",
                            )

                            feedback_text = st.text_area(
                                "Reviewer Feedback",
                                key=f"feedback_{item_id}",
                            )

                            reject_submit = st.form_submit_button(
                                "Reject / Send Feedback"
                            )

                            if reject_submit:
                                if (
                                    reason == "incorrect_ai_category"
                                    and corrected_category == "Not specified"
                                ):
                                    st.warning(
                                        "Select a corrected category "
                                        "for an incorrect AI category."
                                    )
                                else:
                                    params = {
                                        "review_reason": reason,
                                        "feedback": feedback_text,
                                    }

                                    if corrected_category != "Not specified":
                                        params["corrected_category"] = corrected_category

                                    response = api_request(
                                        "PUT",
                                        f"/review-queue/{item_id}/reject",
                                        params=params,
                                    )

                                    if response is not None:
                                        if response.is_success:
                                            st.success("Review feedback submitted.")
                                            st.rerun()
                                        else:
                                            st.error(
                                                f"Rejection failed: "
                                                f"{response.text[:1000]}"
                                            )
                    if st.button(
                        "Delete Review",
                        key=f"delete_{item_id}",
                        use_container_width=True,
                    ):
                        response = api_request(
                            "DELETE",
                            f"/review-queue/{item_id}",
                        )
                        if response is not None:
                            if response.is_success:
                                st.success("Review record deleted.")
                                st.rerun()
                            else:
                                st.error(
                                        f"Deletion failed: {response.text[:1000]}"
                                )


# --------------------------------------------------
# INGESTION HISTORY
# --------------------------------------------------

elif page == "Ingestion History":

    st.title("Catalog Ingestion History")
    st.write("Review catalog ingestion activity and processing outcomes.")

    events = get_data("/ingestion-events")
    if events is not None:
        rows = events if isinstance(events, list) else events.get("events", []) if isinstance(events, dict) else []
        if not rows:
            st.info("No ingestion events are available.")
        else:
            search = st.text_input("Search ingestion events")
            status_values = sorted({
                str(row.get("status") or "Unknown")
                for row in rows if isinstance(row, dict)
            })
            status_filter = st.selectbox("Status", ["All"] + status_values)
            filtered = []
            query = search.strip().lower()
            for row in rows:
                if not isinstance(row, dict):
                    continue
                if status_filter != "All" and str(row.get("status") or "Unknown") != status_filter:
                    continue
                if query and query not in " ".join(str(value or "") for value in row.values()).lower():
                    continue
                filtered.append(row)
            st.metric("Visible Events", len(filtered))
            st.dataframe(
                pd.json_normalize(filtered),
                use_container_width=True,
                hide_index=True,
            )


# --------------------------------------------------
# MONITORING
# --------------------------------------------------

elif page == "Monitoring":

    st.title("Platform Monitoring")

    tab1, tab2, tab3 = st.tabs([
        "Overview",
        "Drift Monitoring",
        "Human Feedback Quality",
    ])

    with tab1:
        st.subheader("Operational Metrics")
        metrics = get_data("/metrics")
        if metrics:
            dataset = metrics.get("dataset", {})
            embeddings = metrics.get("embeddings", {})
            predictions = metrics.get("prediction_monitoring", {})
            feedback = metrics.get("feedback_monitoring", {})
            queue = metrics.get("review_queue_monitoring", {})
            ingestion = metrics.get("ingestion_monitoring", {})
            cols = st.columns(4)
            cols[0].metric("Catalog Products", metric_value(dataset, "total_products"))
            cols[1].metric("Embeddings", metric_value(embeddings, "total_embeddings"))
            cols[2].metric("Predictions", metric_value(predictions, "total_predictions"))
            cols[3].metric("Pending Reviews", metric_value(queue, "pending_reviews"))
            cols = st.columns(4)
            cols[0].metric("Approved Reviews", metric_value(feedback, "approved_reviews"))
            cols[1].metric("Rejected Reviews", metric_value(feedback, "rejected_reviews"))
            cols[2].metric("Processed Ingestion", metric_value(ingestion, "processed_events"))
            cols[3].metric("Failed Ingestion", metric_value(ingestion, "failed_events"))

    with tab2:
        st.subheader("Model Drift Monitoring")
        drift = get_data("/drift-monitoring")
        if drift:
            if isinstance(drift, dict):
                overall_status = str(drift.get("overall_status") or "UNKNOWN")
                st.markdown(
                    f"**Overall drift status:** "
                    f"`{overall_status.replace('_', ' ').upper()}`"
                )
                baseline_date = drift.get("baseline_date")
                if baseline_date:
                    st.caption(f"Baseline date: {baseline_date}")

                if overall_status == "INSUFFICIENT_DATA":
                    st.info(
                        "There are not enough recent prediction samples to "
                        "evaluate drift reliably. Signal results will update "
                        "when the minimum sample requirement is met."
                    )

                signal_entries = [
                    (key, value)
                    for key, value in drift.items()
                    if isinstance(value, dict)
                    and ("status" in value or "signal" in value)
                ]

                if not signal_entries:
                    st.info("No drift signal details were returned by the API.")

                for signal_key, signal in signal_entries:
                    signal_name = str(
                        signal.get("signal") or signal_key
                    ).replace("_", " ").title()
                    st.markdown(f"#### {signal_name}")
                    signal_status = str(signal.get("status") or "UNKNOWN")
                    st.markdown(
                        f"Status: `{signal_status.replace('_', ' ').upper()}`"
                    )

                    cols = st.columns(3)
                    cols[0].metric(
                        "Baseline Samples",
                        signal.get("baseline_count")
                        if signal.get("baseline_count") is not None
                        else "N/A",
                    )
                    cols[1].metric(
                        "Current Samples",
                        signal.get("current_count")
                        if signal.get("current_count") is not None
                        else "N/A",
                    )
                    psi = signal.get("psi")
                    cols[2].metric(
                        "Population Stability Index",
                        f"{psi:.4f}"
                        if isinstance(psi, (int, float))
                        and not isinstance(psi, bool)
                        else "N/A",
                    )

                    baseline_distribution = signal.get("baseline_distribution")
                    current_distribution = signal.get("current_distribution")
                    if isinstance(baseline_distribution, dict) or isinstance(
                        current_distribution, dict
                    ):
                        baseline_distribution = (
                            baseline_distribution
                            if isinstance(baseline_distribution, dict)
                            else {}
                        )
                        current_distribution = (
                            current_distribution
                            if isinstance(current_distribution, dict)
                            else {}
                        )
                        categories = list(dict.fromkeys([
                            *baseline_distribution.keys(),
                            *current_distribution.keys(),
                        ]))
                        distribution_df = pd.DataFrame({
                            "Category / Bucket": categories,
                            "Baseline": [
                                baseline_distribution.get(category)
                                for category in categories
                            ],
                            "Current": [
                                current_distribution.get(category)
                                for category in categories
                            ],
                        })
                        st.dataframe(
                            distribution_df,
                            use_container_width=True,
                            hide_index=True,
                        )
                    elif signal_status == "INSUFFICIENT_DATA":
                        st.caption(
                            "Distribution comparison is unavailable until "
                            "the current sample is large enough."
                        )
            else:
                st.info("The drift endpoint returned an unexpected response format.")
        else:
            st.info("Drift monitoring data is not currently available.")

    with tab3:
        st.subheader("Human Feedback Quality")
        feedback_quality = get_data("/human-feedback-quality")
        if feedback_quality:
            if isinstance(feedback_quality, dict):
                feedback_status = str(
                    feedback_quality.get("status") or "UNKNOWN"
                )
                st.markdown(
                    f"**Evaluation status:** "
                    f"`{feedback_status.replace('_', ' ').upper()}`"
                )
                if feedback_status == "INSUFFICIENT_DATA":
                    minimum_samples = feedback_quality.get(
                        "minimum_validated_samples"
                    )
                    validated_samples = feedback_quality.get(
                        "validated_predictions"
                    )
                    if isinstance(minimum_samples, int) and isinstance(
                        validated_samples, int
                    ):
                        st.info(
                            f"Feedback quality needs at least "
                            f"{minimum_samples} validated reviews; "
                            f"{validated_samples} are currently available."
                        )
                    else:
                        st.info(
                            "There is not enough validated feedback to "
                            "calculate stable quality indicators yet."
                        )

                count_labels = {
                    "reviewed_predictions": "Total Feedback",
                    "validated_predictions": "Validated Reviews",
                    "validated_correct": "Validated Correct",
                    "corrections": "Corrected Reviews",
                    "unresolved_reviews": "Unresolved Reviews",
                    "minimum_validated_samples": "Minimum Validated Samples",
                }
                rate_labels = {
                    "validated_accuracy": "Validated Accuracy",
                    "correction_rate": "Correction Rate",
                }
                metrics = []
                for key, label in count_labels.items():
                    value = feedback_quality.get(key)
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        metrics.append((label, f"{value:,}" if isinstance(value, int) else f"{value:g}"))
                for key, label in rate_labels.items():
                    value = feedback_quality.get(key)
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        metrics.append((label, f"{value:.2%}"))

                known_keys = set(count_labels) | set(rate_labels) | {"status"}
                for key, value in feedback_quality.items():
                    if key in known_keys or not isinstance(value, (int, float)) or isinstance(value, bool):
                        continue
                    label = str(key).replace("_", " ").title()
                    rendered_value = (
                        f"{value:.2%}"
                        if key.endswith(("rate", "accuracy"))
                        else f"{value:,}" if isinstance(value, int) else f"{value:g}"
                    )
                    metrics.append((label, rendered_value))

                for start in range(0, len(metrics), 4):
                    cols = st.columns(min(4, len(metrics) - start))
                    for col, (label, value) in zip(cols, metrics[start:start + 4]):
                        col.metric(label, value)

                if not metrics:
                    st.info(
                        "The endpoint returned no numeric feedback quality "
                        "metrics to display."
                    )
            else:
                st.info(
                    "The human feedback quality endpoint returned an "
                    "unexpected response format."
                )
        else:
            st.info("Human feedback quality data is not currently available.")


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

elif page == "Model Evaluation":

    st.title("Model Evaluation")
    st.write(
        "View model evaluation metrics, saved evaluation reports "
        "and model version history."
    )

    tab1, tab2, tab3 = st.tabs([
        "Latest Evaluation",
        "Evaluation History",
        "Model Versions",
    ])

    with tab1:
        st.subheader("Latest Model Evaluation")
        latest = get_data("/model-evaluation/latest")
        if latest:
            splits = latest.get("splits", {})
            validation = splits.get("validation", {})
            test = splits.get("test", {})
            cols = st.columns(4)
            cols[0].metric("Validation Accuracy", f"{validation.get('accuracy'):.2%}" if isinstance(validation.get("accuracy"), (int, float)) else "N/A")
            cols[1].metric("Test Accuracy", f"{test.get('accuracy'):.2%}" if isinstance(test.get("accuracy"), (int, float)) else "N/A")
            cols[2].metric("Test Macro F1", f"{test.get('macro', {}).get('f1_score'):.2%}" if isinstance(test.get("macro", {}).get("f1_score"), (int, float)) else "N/A")
            cols[3].metric("Test Weighted F1", f"{test.get('weighted', {}).get('f1_score'):.2%}" if isinstance(test.get("weighted", {}).get("f1_score"), (int, float)) else "N/A")
            per_category = test.get("per_category")
            if isinstance(per_category, dict) and per_category:
                st.subheader("Test Category Performance")
                st.dataframe(
                    pd.json_normalize(per_category.values()),
                    use_container_width=True,
                    hide_index=True,
                )
            with st.expander("Full Evaluation Report"):
                st.json(latest)

    with tab2:
        st.subheader("Evaluation History")
        history = get_data("/model-evaluation/history")
        show_data_table(history, "No evaluation history is available.")

    with tab3:
        st.subheader("Registered Model Versions")
        versions = get_data("/model-versions")
        show_data_table(versions, "No model versions are available.")
