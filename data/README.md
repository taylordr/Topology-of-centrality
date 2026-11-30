# Data for additional networks

Download the files below into this folder, then run, for example,

```bash
python network_compare_tda.py --file data/polblogs.gml --name polblogs --title "Political blogs"
```

These networks were used by Kojaku & Masuda (Phys. Rev. E 96, 052313, 2017;
New J. Phys. 20, 043012, 2018) to show multiple core–periphery pairs.

| Network | Source | File |
|---|---|---|
| Political blogs (Adamic & Glance 2005) | Mark Newman's network data page: https://public.websites.umich.edu/~mejn/netdata/ | `polblogs.zip` → `polblogs.gml` |
| Political blogs (alternative) | Netzschleuder: https://networks.skewed.de/net/polblogs | GML or CSV download |
| Network science co-authorship (Newman 2006) | Mark Newman's network data page: https://public.websites.umich.edu/~mejn/netdata/ | `netscience.zip` → `netscience.gml` |
| Network science co-authorship (alternative) | figshare: https://figshare.com/articles/dataset/coauthorship_network_of_scientists_working_on_network_theory_and_experiment/1149950 | `netscience.gml` |
| Worldwide airports (OpenFlights) | Netzschleuder: https://networks.skewed.de/net/openflights | GML download |
| Worldwide airports (raw) | OpenFlights: https://openflights.org/data.html | `routes.dat` (build an edge list from source/destination airport IDs) |

Notes

* `polblogs.gml` is a directed multigraph with isolated blogs; the loader
  symmetrizes it, removes duplicates and keeps the largest component
  (about 1,220 blogs). Each node's `value` attribute is its political leaning.
* `netscience.gml` has 1,589 scientists in many components; the largest
  component has 379.
* Please cite the original data sources listed on each page.
