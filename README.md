# EmbeddingExplorer

Tools and notebooks for downloading and exploring **geospatial foundation-model (GeoFM) embeddings**,
starting with Google DeepMind's **AlphaEarth** annual satellite embeddings: map them as RGB colours and
see how similar or different places are.

## Setup

```bash
conda env create -f environment.yml        # first time
conda env update -n embedding-explorer -f environment.yml   # after changes
conda activate embedding-explorer
jupyter lab
```

## Attribution

The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind.
(CC-BY 4.0)
