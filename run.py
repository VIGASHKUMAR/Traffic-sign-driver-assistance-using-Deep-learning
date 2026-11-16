"""Start the app: python run.py, then open http://127.0.0.1:8000"""
import argparse
import logging

from waitress import serve

from adas.web import create_app

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    print(f"Traffic sign ADAS: http://{args.host}:{args.port}")
    serve(create_app(), host=args.host, port=args.port, threads=8)
