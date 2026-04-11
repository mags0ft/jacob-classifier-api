"""
Main application control flow.
"""

from flask import Flask, session

from .api import api_v1_bp
from .rate_limiting import limiter


def create_app() -> Flask:
    """
    Creates the Flask application for the API endpoint.
    """

    app = Flask(__name__)

    app.register_blueprint(api_v1_bp)

    limiter.init_app(app)

    @app.after_request
    def add_csp(response):
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self'"
        )

        return response

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(port=3910, debug=True)
else:
    application = create_app()
