from app.config import Settings
from app.graph.inmemory_repo import InMemoryGraphRepository
from app.graph.neo4j_repo import Neo4jGraphRepository


def create_graph_repository(settings: Settings, force_in_memory: bool = False):
    if force_in_memory or str(getattr(settings, "graph_backend", "neo4j")).lower() == "memory":
        repo = InMemoryGraphRepository()
        repo.ensure_schema()
        return repo
    repo = Neo4jGraphRepository(
        uri=settings.neo4j_uri,
        user=settings.neo4j_user,
        password=settings.neo4j_password,
        database=settings.neo4j_database,
    )
    repo.ensure_schema()
    return repo

