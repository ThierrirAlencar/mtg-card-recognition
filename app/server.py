from flask_openapi3.openapi import OpenAPI

def create_app():
    app = OpenAPI(
        doc_prefix="/docs",
        import_name=__name__
    )

    # from app.core.env import DATABASE_URL

    # app.config["SQLALCHEMY_DATABASE_URI"] = DATABASE_URL

    with app.app_context():
        #api_routes(app=app)
        #db = init_db(app=app)
        pass;
    return app;