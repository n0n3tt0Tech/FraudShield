# Storefront Client (Separate Frontend)

This is a **completely separate** Shopify-style client frontend for your fraud detection backend.

It connects to:
- `GET /client-context` for IP and location context
- `POST /transaction` for card auth (Layer 1) + fraud model prediction (Layer 2)

## Run

1) Start backend first:

```bash
cd "/home/xyrix/Documents/FYP-3.2"
python Flask_api.py --host 127.0.0.1 --port 5000
```

2) Start this frontend (new terminal):

```bash
cd "/home/xyrix/Documents/FYP-3.2/storefront-client"
python -m http.server 5501
```

3) Open in browser:

`http://localhost:5501`

## Notes

- This frontend is intentionally independent from `fraud-detection-dashboard`.
- For local setup, IP location may appear as `Unknown` and can be edited manually.
- Device location and IP location are separate fields to realistically simulate suspicious mismatches.
