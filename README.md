# Figures of the LEoPart-x README

This branch holds the images shown in the README of the `main` branch,
and the scripts that draw them. It shares no history with `main`.

To redraw them, install LEoPart-x with `matplotlib`, `imageio` and
`pillow`, then in `scripts/`:

```bash
python3 hero.py ../../demo/demo_image/leopard.jpg  # path of the image on main
python3 projection.py
python3 conservation.py
mpirun -n 4 python3 parallel.py
```

Each writes its images to the directory above `scripts/`.

`hero.gif` is drawn from "Leopard" by Mark Kent (flamesworddragon),
licensed under CC BY-SA 2.0
([Flickr](https://www.flickr.com/photos/31343702@N06/5710239437)), and
is shared under the same licence.
