
import json
from pathlib import Path
from datetime import datetime, timezone

file_path = Path("data/Health_and_Personal_Care.jsonl")

count = 0
earliest = None
latest = None

with file_path.open("r", encoding="utf-8") as file:
    for line in file:
        review = json.loads(line)
        timestamp = review.get("timestamp")

        if timestamp is not None:
            date = datetime.fromtimestamp(
                timestamp / 1000, tz=timezone.utc
            )
            earliest = date if earliest is None or date < earliest else earliest
            latest = date if latest is None or date > latest else latest

        count += 1

print("Total reviews:", count)
print("Earliest review:", earliest)
print("Latest review:", latest)
