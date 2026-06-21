# Atlas CLI

Upload a dataset with the push command:

```bash
atlas dataset push ./data.csv --name sales --format csv
```

The `atlas dataset push` command uploads a local file and creates a new dataset. Use
`atlas dataset list` to see existing datasets and `atlas restore` to recover a deleted one.
