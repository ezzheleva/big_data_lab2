from pyspark import SparkConf, SparkContext

def parse_neighbors(line):
    parts = [p.strip() for p in line.strip().split()]
    if len(parts) == 0:
        return None
    if len(parts) == 1:
        return (parts[0], [])
    return (parts[0], parts[1:])

def compute_contribs(neighbors, rank):
    num_neighbors = len(neighbors)
    if num_neighbors == 0:
        return []
    return [(n, rank / num_neighbors) for n in neighbors]

def main(sc, filename, d=0.85, num_iterations=10):
    print(f"\nОбробка файлу: {filename}")
    
    lines = sc.textFile(filename).filter(lambda l: l.strip() != "")
    links = (
        lines.map(parse_neighbors)
        .filter(lambda x: x is not None)
        .reduceByKey(lambda x, y: x + y)
        .cache()
    )

    ranks = links.mapValues(lambda _: 1.0)

    for i in range(num_iterations):
        contribs = (
            links.join(ranks)
            .flatMap(lambda x: compute_contribs(x[1][0], x[1][1]))
        )

        updated = contribs.reduceByKey(lambda x, y: x + y)

        ranks = links.leftOuterJoin(updated).mapValues(
            lambda x: (1 - d) + d * (x[1] if x[1] is not None else 0.0)
        )

    results = ranks.collect()
    print("\nPageRank результати:")
    for page, rank in sorted(results, key=lambda x: -x[1]):
        print(f"{page}: {rank:.4f}")

if __name__ == "__main__":
    conf = SparkConf().setAppName("PageRankMapReduce").setMaster("local[*]")
    sc = SparkContext(conf=conf)

    filenames = ["data1.txt", "data2.txt", "data3.txt", "data4.txt", "data5.txt"]
    for file in filenames:
        main(sc, file)

    sc.stop()
