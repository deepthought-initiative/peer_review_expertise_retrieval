import datetime as dt
import os
import re
import ads


def get_token():
    token = os.getenv("ADS_DEV_KEY")
    if not token:
        raise EnvironmentError(
            "Set ADS_DEV_KEY before querying ADS. "
            "Get a token at https://ui.adsabs.harvard.edu/user/settings/token"
        )
    return token

def fetch_papers_ads(
    reviewers,
    deadline,
    max_papers=25,
    lookback_years=5,
    first_author_only=False,
    include_authors=False):
    """Fetch refereed papers available before a specified deadline.
    
    max_papers and lookback_years are usde for two retrieval ablations.
    """

    deadline_dt = dt.datetime.strptime(deadline, "%Y-%m-%dT%H:%M:%SZ")
    
    start = deadline_dt - dt.timedelta(days=365 * lookback_years)
    ads.config.token = get_token()
    fields = ["title", "abstract"]
    if include_authors:
        fields.append("author")

    papers_by_reviewer = {}
    for reviewer_id, name in reviewers.items():
        author = f'"^{name}"' if first_author_only else f'"{name}"'
        query = (
            f'author:{author} AND property:refereed '
            f'entdate:["{start:%Y-%m-%dT%H:%M:%SZ}" '
            f'TO "{deadline_dt:%Y-%m-%dT%H:%M:%SZ}"]'
        )
        results = ads.SearchQuery(q=query, fl=fields, rows=max_papers)

        papers = []
        for record in results:
            abstract = record.abstract
            paper = {
                "title": record.title[0],
                "abstract": abstract,
            }
            if include_authors:
                paper["authors"] = list(record.author or [])
            papers.append(paper)
        papers_by_reviewer[reviewer_id] = papers

    return papers_by_reviewer

def build_ads_synthetic_dataset(
    deadline,
    max_proposals=100,
    max_reviewers=100,
    papers_per_reviewer=25,
    terms=("HST", "JWST"),
):
    """Build an HST/JWST corpus .

    ``proposals`` contain ``proposal_id == bibcode``. ``reviewers`` is the
    unique first-author pool, and ``reviewer_papers`` is keyed by those names;
    no synthetic reviewer IDs are generated.
    """
    
    ads.config.token = get_token()
    bibcode_query = " OR ".join(
        f"bibcode:{term.lower()}*" for term in terms
    )
    bibstem_query = " OR ".join(
        f"bibstem:{term.lower()}*" for term in terms
    )
    proposal_query = (
        f"doctype:proposal AND ({bibcode_query} OR {bibstem_query})"
    )
    fields = [
        "bibcode", "bibstem", "title", "abstract", "author", "pubdate"
    ]
    records = ads.SearchQuery(
        q=proposal_query,
        fl=fields,
        sort="date desc",
        rows= max_proposals
    )

    proposals = []
    first_authors = []
    for record in records:
        authors = list(record.author or [])
        first_author = authors[0]
        proposal = {
            "proposal_id": record.bibcode,
            "bibcode": record.bibcode,
            "title": record.title[0],
            "abstract": record.abstract,
            "authors": authors,
            "first_author": first_author,
            "pubdate": record.pubdate
        }
        proposals.append(proposal)
        first_authors.append(first_author)

    reviewer_names = list(dict.fromkeys(first_authors))[:max_reviewers]
    reviewer_papers = fetch_papers_ads(
        {name: name for name in reviewer_names},
        deadline=deadline,
        max_papers=papers_per_reviewer,
        include_authors=False,
    )

    return {
        "proposal_query": proposal_query,
        "proposals": proposals,
        "reviewers": reviewer_names,
        "reviewer_papers": reviewer_papers,
    }
