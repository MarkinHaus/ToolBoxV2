"""The main site: pages of dist/, API, login and WS of the mods. `tb workers` serves it unless
workers.app in the manifest (or --app) names another FastTB app."""
from .endpoint import dist_dir
from .errors import WebError
from .fasttb import FastTB
from .fasttb_handler import FastTBHandler

app = FastTB(title="ToolBox")
app.serve_login_assets = True


@app.get("/", auth=False)
def open_index():
    dist = dist_dir()
    page = next((p for n in ("index.html", "mainPagen.html") if dist and (p := dist / n).is_file()), None)
    if page is None:
        raise WebError("dist/index.html is missing. Build it: tb gui build, or npm run build")
    return FastTBHandler._serve_static_file(str(page))
