# Lafora 3D Guidance Experience

An interactive 3D educational site for exploring Lafora disease symptoms, genetic testing, and program information. The landing page opens directly to the animated 3D helix flow; no chatbot is served or initialized.

## Run locally

Install the lightweight API dependencies and start the site:

```powershell
python -m pip install -r hospital_api/requirements.txt
python -m uvicorn chatbot.app.main:app --host 127.0.0.1 --port 8001
```

Open <http://127.0.0.1:8001/>.

## 3D experience

- Animated 3D helix with scroll-linked information panels
- Educational topics drawer and testing information section
- Spoken introduction using the browser's speech synthesis
- Health and guidance-data endpoints for the page

The site provides educational information only. It does not diagnose Lafora disease or determine official program eligibility. Program staff and qualified clinicians make those decisions.

## API

- `GET /` and `GET /hospital-site` — 3D guidance page
- `GET /program/topics` — educational topics shown on the page
- `GET /program/policy` — public program information
- `GET /health` — service health

Chat endpoints are not mounted.

## Docker

Build and run the standalone 3D guide:

```powershell
docker build -t lafora-3d-guide .
docker run --rm -p 8001:80 lafora-3d-guide
```

The container includes only the 3D site and the small API/data dependencies it needs; it does not install or train the chatbot NLP models.
