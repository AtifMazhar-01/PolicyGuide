"""PolicyGuide • local-first Streamlit workspace."""
import os
import hashlib
from src.library import Library, import_batch, FIELDS, UNKNOWN
import streamlit as st
import config
from llm_client import Gemini, GeminiError
from src.indexing import catalog, build
from src.memory import create_memory, format_history, add_exchange
from src.rag_pipeline import ask_policy, search_library

st.set_page_config(page_title="PolicyGuide", page_icon="📖", layout="wide")
st.markdown(
    """<style>
.block-container{max-width:1210px;padding-top:3.4rem}
h1,h2,h3{letter-spacing:-.035em}
.eyebrow{font-size:.75rem;color:#096c63;font-weight:700;letter-spacing:.13em}
[data-testid="stSidebar"] h2{font-size:1.55rem}
[data-testid="stVerticalBlockBorderWrapper"]{background:#fff}
</style>""",
    unsafe_allow_html=True,
)
ss = st.session_state
if "temporary" not in ss:
    ss.temporary = {}
    ss.upload_seq = 0


@st.cache_resource(show_spinner=False)
def public_index(key, digest):
    meta = catalog()[key]
    return build((config.DOCS / meta["filename"]).read_bytes(), meta, cache=True)


def index_for(key):
    if key in ss.temporary:
        return ss.temporary[key][0]
    if key in saved:
        return library.load(key)
    meta = catalog()[key]
    return public_index(
        key, hashlib.sha256((config.DOCS / meta["filename"]).read_bytes()).hexdigest()
    )


def reset():
    ss.conversation = []
    ss.histories = {}


with st.sidebar:
    st.markdown("## PolicyGuide")
    st.caption("Health insurance  /  India")
    mode = st.radio(
        "Workspace",
        ["Ask a policy", "Compare two", "Search all", "Library"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Answer settings**")
    secret = config.GEMINI_API_KEY or st.text_input(
        "Gemini API key",
        type="password",
        help="Optional. For local search, leave empty.",
    )
    use = st.toggle("Gemini explanations", value=bool(secret), disabled=not secret)
    if use:
        model = st.text_input("Model ID", config.GEMINI_MODEL)
        expand = st.checkbox("Multi-query search", value=True)
        st.caption(
            "Sends your question, recent conversation and selected excerpts to Google. Avoid personal or medical data."
        )
    else:
        model = ""
        expand = False
        st.caption("Local mode · Search and compare excerpts without an API key.")
    debug = st.checkbox("Show retrieval details")
    if st.button("Clear conversation", use_container_width=True):
        reset()
    st.divider()
    st.caption(
        "Independent study project. Check your policy schedule and endorsements with the insurer. No claim decisions or medical advice."
    )

class SessionLibrary:
    """import_batch checks persisted entries even for session-only uploads."""

    @staticmethod
    def entries():
        return {}


# Only a trusted local installation should opt in to the shared SQLite store.
local_mode = os.getenv("POLICYGUIDE_LOCAL", "0") == "1"
library = Library() if local_mode else SessionLibrary()
saved = library.entries()
for key in set(saved).intersection(ss.temporary):
    del ss.temporary[key]
items = {**catalog(), **saved, **{k: pair[0].meta for k, pair in ss.temporary.items()}}


def label(k):
    m = items[k]
    return m["name"] + (" · " + k[:7] if k in saved or k in ss.temporary else "")


def describe(m):
    return "  ·  ".join(
        str(v) for v in [m["insurer"], m["kind"], m["uin"], m.get("version")] if v
    )


if mode == "Library":
    st.title("Policy library")
    st.caption(
        f"{len(catalog())} bundled   ·   {len(saved)} saved locally   ·   {len(ss.temporary)} session only"
    )
    st.write(
        "Use public policy wordings. Verify the detected details against each original before relying on them."
    )
    with st.container(border=True):
        up = st.file_uploader(
            "Add PDFs, TXT or DOCX files",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
            key=f"upload{ss.upload_seq}",
        )
        if local_mode:
            private = st.checkbox(
                "Session only · forget these files on restart", value=False
            )
            st.caption(
                "15 MB per file. Use searchable PDFs. Saved documents and indexes are stored unencrypted on this computer. Only import files you trust."
            )
        else:
            private = True
            st.caption(
                "15 MB per file. Use searchable PDFs. Uploads are available only "
                "in this session and may disappear on refresh. Use public documents only."
            )
        if st.button("Index selected files", type="primary", disabled=not up):
            report = []
            bar = st.progress(0)
            for i, f in enumerate(up, 1):
                bar.progress((i - 1) / len(up), text=f"Indexing {i} of {len(up)}")
                report.extend(
                    import_batch(
                        [(f.name, f.getvalue())], library, ss.temporary, private
                    )
                )
            ss["report"] = report
            ss.upload_seq += 1
            reset()
            st.rerun()
    if ss.get("report"):
        st.dataframe(ss.report, hide_index=True, width="stretch")
    if ss.temporary and st.button("Remove all session documents"):
        ss.temporary.clear()
        ss.report = []
        reset()
        st.rerun()
    for k in [*ss.temporary, *saved, *catalog()]:
        m = items[k]
        with st.container(border=True):
            st.subheader(m["name"])
            st.text(describe(m))
            st.caption(
                m["filename"]
                + " · "
                + (
                    "Saved locally"
                    if k in saved
                    else "Session only"
                    if k in ss.temporary
                    else "Bundled"
                )
            )
            if k in saved or k in ss.temporary:
                if not m.get("extracted_name") and not m.get("reviewed"):
                    st.caption("Policy title not detected. Using the filename.")
                with st.expander("Review metadata"):
                    with st.form("edit" + k):
                        values = {
                            f: st.text_input(title, m[f], max_chars=180, key=k + f)
                            for f, title in zip(
                                FIELDS,
                                [
                                    "Policy name",
                                    "Insurer",
                                    "UIN",
                                    "Version",
                                    "Document type",
                                ],
                            )
                        }
                        if st.form_submit_button("Save details"):
                            if (
                                not values["name"].strip()
                                or values["name"].strip() == UNKNOWN
                            ):
                                st.error("Please enter a policy name.")
                            else:
                                if k in saved:
                                    library.update(k, values)
                                else:
                                    meta = ss.temporary[k][0].meta
                                    meta.update(
                                        {
                                            f: v.strip() or UNKNOWN
                                            for f, v in values.items()
                                        },
                                        reviewed=True,
                                    )
                                    for doc in [
                                        *ss.temporary[k][0].children,
                                        *ss.temporary[k][0].parents.values(),
                                    ]:
                                        doc.metadata.update(meta)
                                reset()
                                st.rerun()
            raw = (
                library.original(k)
                if k in saved
                else ss.temporary[k][1]
                if k in ss.temporary
                else (config.DOCS / m["filename"]).read_bytes()
            )
            left, right = st.columns(2)
            left.download_button(
                "Download document", raw, file_name=m["filename"], key="download" + k
            )
            if m.get("url"):
                right.link_button("Insurer original ↗", m["url"])
            elif k in saved:
                with right.expander("Delete saved document"):
                    st.caption(
                        "Deletes the local copy and its index. This cannot be undone."
                    )
                    if st.button("Confirm deletion", key="del" + k):
                        library.delete(k)
                        ss.report = []
                        reset()
                        st.rerun()
            elif local_mode and right.button("Keep on this computer", key="save" + k):
                library.save(*ss.temporary.pop(k))
                reset()
                st.rerun()
    st.stop()

all_mode = mode == "Search all"
compare = mode == "Compare two"
st.markdown(
    '<div class="eyebrow">POLICYGUIDE &nbsp; / &nbsp; DOCUMENT RESEARCH</div>',
    unsafe_allow_html=True,
)
st.title(
    "Search all policies"
    if all_mode
    else "Compare two policies"
    if compare
    else "Ask a policy"
)
if all_mode:
    st.write(
        "Search all documents at once. Each result keeps its own policy, page numbers and evidence."
    )
    keys = list(items)
    st.caption(
        f"{len(keys)} documents · {len(saved)} local uploads · {len(ss.temporary)} temporary uploads"
    )
    if use:
        st.caption(
            "Gemini can receive excerpts from any matching document, including uploads. Turn off explanations to keep the search local."
        )
else:
    st.write(
        "Compare the same question against each document independently."
        if compare
        else "Find the clause behind a benefit, waiting period or exclusion."
    )
    cols = st.columns(2) if compare else [st.container()]
    a = cols[0].selectbox(
        "Policy A" if compare else "Policy document",
        list(items),
        format_func={k: label(k) for k in items}.__getitem__,
    )
    keys = [a]
    if compare:
        keys.append(
            cols[1].selectbox(
                "Policy B",
                [k for k in items if k != a],
                format_func={k: label(k) for k in items}.__getitem__,
            )
        )
    for col, k in zip(cols, keys):
        col.caption(describe(items[k]))
scope = (
    mode,
    tuple((k, describe(items[k]), label(k)) for k in keys),
    use,
    model,
    expand,
)
if ss.get("scope") != scope:
    reset()
    ss.scope = scope


def render_library(result):
    matches = result["matches"]
    st.caption(
        f"{len(matches)} matches from {result['count']} documents · {result['seconds']} seconds"
    )
    for warning in result["warnings"]:
        st.warning(warning)
    for key, reason in result["failures"]:
        st.warning(f"Could not search {label(key)} ({reason}).")
    if not matches:
        st.info("No supporting excerpts passed the relevance check.")
    if debug:
        st.json(dict(queries=result["queries"], excerpts_for_gemini=result["sent"]))
    if result["sent"]:
        st.caption(
            "Gemini sees up to 16 passages. Documents without a supported explanation show local excerpts."
        )
    for match in matches:
        with st.container(border=True):
            st.subheader(label(match["key"]))
            st.caption(describe(match["meta"]))
            st.text(match["meta"]["filename"])
            if "finding" in match:
                finding = match["finding"]
                st.text(
                    finding["text"]
                    + " "
                    + " ".join(f"[{n}]" for n in finding["sources"])
                )
            if debug:
                st.caption(
                    f"Best cross-encoder score {match['score']} · {match['children']} child hits · {match['parents']} parents"
                )
            for j, ref in enumerate(match["refs"]):
                page = ref["page"]
                title = f"[{ref['id']}] " + (
                    f"PDF page {page}" if page else "Document passage"
                )
                if ref.get("end_page") and ref["end_page"] != page:
                    title += f"–{ref['end_page']}"
                with st.expander(title, expanded=j == 0 and "finding" not in match):
                    st.text(ref["text"])
                    if match["meta"].get("url"):
                        st.link_button(
                            "View original page ↗",
                            match["meta"]["url"] + f"#page={page}",
                        )


def render(result):
    m = result["meta"]
    st.subheader(m["name"])
    for warning in result["warnings"]:
        st.warning(warning + " Showing local evidence only.")
    answer = result["answer"]
    if not result["refs"]:
        st.warning(
            "Insufficient evidence. No passage passed the relevance check. Try a different clause or a more specific question."
        )
    elif answer:
        st.markdown("**" + answer["status"] + "**")
        for row in answer["findings"]:
            st.text(row["label"] + "   " + " ".join(f"[{i}]" for i in row["sources"]))
            st.text(row["text"])
        if answer.get("gap"):
            st.info(answer["gap"])
    else:
        st.caption("Retrieved excerpts · Check the complete clause and exceptions.")
    for ref in result["refs"]:
        page = ref["page"]
        title = f"[{ref['id']}]  " + (
            f"PDF page {page}" if page else "Document passage"
        )
        if ref.get("end_page") and ref["end_page"] != page:
            title += f"–{ref['end_page']}"
        with st.expander(title, expanded=not answer and ref["id"] == 1):
            st.text(ref["text"])
            if m.get("url"):
                st.link_button("View original page ↗", m["url"] + f"#page={page}")
    if debug:
        with st.expander("Retrieval details"):
            st.write(
                f"{result['children']} child hits · {result['parents']} parents · {result['seconds']}s"
            )
            st.json(
                dict(
                    queries=result["queries"],
                    page_and_cross_encoder_logit=result["scores"],
                    threshold=config.MIN_RERANK_SCORE,
                )
            )
            st.caption(
                "Exact clause matches may be promoted after thresholding. Scores are not probabilities."
            )


samples = [
    "What is the waiting period for pre-existing diseases?",
    "How long is the free look period?",
    "What are the limits on cataract treatment?",
]
with st.form("ask"):
    question = st.text_input(
        "Your question",
        placeholder="What documents are needed for reimbursement?",
        max_chars=600,
    )
    send = st.form_submit_button(
        "Search library"
        if all_mode
        else "Compare evidence"
        if compare
        else "Search policy",
        type="primary",
    )
for col, example in zip(st.columns(3), samples):
    if col.button(example, use_container_width=True):
        question = example
        send = True
if send and question.strip():
    try:
        client = Gemini(secret, model.strip()) if use else None
        if all_mode:
            history = ss.histories.setdefault("all", create_memory())
            bar = st.progress(0)
            results = search_library(
                keys,
                index_for,
                question.strip(),
                client,
                format_history(history),
                expand,
                lambda i, n: bar.progress(
                    (i - 1) / n, text=f"Searching document {i} of {n}"
                ),
            )
            bar.empty()
            notes = [
                m["meta"]["name"] + " " + m["finding"]["text"]
                for m in results["matches"]
                if "finding" in m
            ]
            if notes:
                add_exchange(history, question, " ".join(notes))
        else:
            results = []
            for key in keys:
                with st.spinner("Reading " + label(key) + "…"):
                    history = ss.histories.setdefault(key, create_memory())
                    res = ask_policy(
                        index_for(key),
                        question.strip(),
                        client,
                        format_history(history),
                        expand,
                    )
                    results.append(res)
            for key, res in zip(keys, results):
                if res["answer"]:
                    add_exchange(
                        ss.histories[key], question, str(res["answer"]["findings"])
                    )
        ss.conversation = ([(question, results)] + ss.conversation)[:6]
    except (GeminiError, ValueError, FileNotFoundError) as exc:
        st.error(str(exc))
if not ss.conversation:
    st.caption(
        "Try a question above. Change the document or answer mode to start a fresh conversation."
    )
for q, reslist in ss.conversation:
    st.divider()
    st.text(q)
    if all_mode:
        render_library(reslist)
        continue
    if len(reslist) == 2:
        rows = []
        for r in reslist:
            answer = r["answer"]
            pages = list(
                dict.fromkeys(
                    str(e["page"])
                    if not e.get("end_page") or e["page"] == e["end_page"]
                    else f"{e['page']}–{e['end_page']}"
                    for e in r["refs"]
                    if e["page"]
                )
            )
            rows.append(
                {
                    "Document": r["meta"]["name"],
                    "Result": answer["status"]
                    if answer
                    else ("Excerpts only" if r["refs"] else "Insufficient evidence"),
                    "PDF pages": ", ".join(pages) or "—",
                    "UIN": r["meta"]["uin"],
                }
            )
        st.dataframe(rows, hide_index=True, width="stretch")
    for col, res in zip(st.columns(len(reslist)), reslist):
        with col.container(border=True):
            render(res)
