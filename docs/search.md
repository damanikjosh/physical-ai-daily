# Search all papers

Every paper the digest has ingested. Each word must appear in the title, authors, abstract, TL;DR or field
name; title matches come first, then newest first. [Papers by field](categories.md) · [Back to digests](index.md)

<form id="search-form" onsubmit="return false">
<input id="q" type="search" placeholder="e.g. tactile dexterous, world model, Levine" aria-label="Search words" size="40" autofocus>
<select id="field" aria-label="Field"><option value="">All fields</option></select>
</form>
<p id="status">Loading the paper database…</p>
<ol id="results"></ol>

<script>
// Plain script, no build step. search.json is written by pipeline/select.py next to this page.
// No double curly braces anywhere here: GitHub Pages runs this page through Liquid.
(function () {
  var MAX_SHOWN = 100;
  var q = document.getElementById("q"), field = document.getElementById("field");
  var status = document.getElementById("status"), list = document.getElementById("results");
  var names = {}, papers = [];
  var params = new URLSearchParams(location.search);
  q.value = params.get("q") || "";

  fetch("search.json").then(function (r) { return r.json(); }).then(function (db) {
    names = db.fields;
    Object.keys(names).forEach(function (key) {
      var o = document.createElement("option");
      o.value = key;
      o.textContent = names[key];
      field.appendChild(o);
    });
    field.value = params.get("field") || "";
    papers = db.papers;
    papers.forEach(function (p) {
      p.title_lc = p.title.toLowerCase();
      p.text = [p.arxiv_id, p.title, p.authors.join(" "), p.abstract, p.tldr || "",
                p.categories.map(function (c) { return names[c]; }).join(" ")].join(" ").toLowerCase();
    });
    render();
  }).catch(function (e) { status.textContent = "Could not load search.json: " + e; });

  q.addEventListener("input", render);
  field.addEventListener("change", render);

  function render() {
    var words = q.value.toLowerCase().split(/\s+/).filter(Boolean), key = field.value;
    var inTitle = function (p) { return words.length > 0 && words.every(function (w) { return p.title_lc.indexOf(w) >= 0; }); };
    var hits = papers.filter(function (p) {
      return (!key || p.categories.indexOf(key) >= 0) && words.every(function (w) { return p.text.indexOf(w) >= 0; });
    });
    hits.sort(function (a, b) { return inTitle(b) - inTitle(a); });  // stable: newest first stays within each group
    status.textContent = hits.length + " of " + papers.length + " papers" +
      (hits.length > MAX_SHOWN ? " (first " + MAX_SHOWN + " shown)" : "");
    list.replaceChildren.apply(list, hits.slice(0, MAX_SHOWN).map(item));
    history.replaceState(null, "", "?" + new URLSearchParams({ q: q.value, field: key }));
  }

  function link(text, href) {
    var a = document.createElement("a");
    a.textContent = text;
    a.href = href;
    return a;
  }

  function item(p) {
    var li = document.createElement("li"), meta = document.createElement("div"), note = document.createElement("div");
    var title = link(p.title, "https://arxiv.org/abs/" + p.arxiv_id);
    title.style.fontWeight = "bold";
    var authors = p.authors.slice(0, 3).join(", ") + (p.authors.length > 3 ? ", et al." : "");
    meta.append(p.first_seen + " · " + authors + " · 🏷 " + p.categories.map(function (c) { return names[c]; }).join(", "));
    if (p.digest) meta.append(" · ", link("digest", "daily/" + p.digest + ".html"));
    note.textContent = p.tldr || (p.abstract.slice(0, 300) + (p.abstract.length > 300 ? "…" : ""));
    if (!p.tldr) note.style.color = "#6a737d";
    li.append(title, meta, note);
    li.style.marginBottom = "0.8em";
    return li;
  }
})();
</script>
