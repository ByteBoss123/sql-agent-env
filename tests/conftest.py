import json, sqlite3, sys
from pathlib import Path
import pytest
sys.path[:0] = [str(Path(__file__).parents[1] / "src"), str(Path(__file__).parents[1] / "examples")]


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "database" / "shop"; d.mkdir(parents=True)
    c = sqlite3.connect(d / "shop.sqlite")
    c.executescript("""CREATE TABLE item(id INTEGER, name TEXT, price REAL);
        INSERT INTO item VALUES (1,'pen',2.0),(2,'book',9.5),(3,'cup',9.5);""")
    c.close()
    q = [("How many items?", "SELECT count(*) FROM item"), ("Names by price?", "SELECT name FROM item ORDER BY price, name"),
         ("Free items?", "SELECT name FROM item WHERE price = 0"), ("Broken", "SELECT nope FROM item")]
    items = [dict(db_id="shop", question=a, query=b) for a, b in q]
    for f in ("dev.json", "train_spider.json"):
        (tmp_path / f).write_text(json.dumps(items))
    return tmp_path
