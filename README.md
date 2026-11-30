## LES TESTS 
4. Comprendre le cycle de vie d'un test
Voici ce qui se passe chaque fois que Pytest exécute un test :
1. Création de la base temporaire
   
   tmp_path crée un répertoire isolé pour le test.
2. Redirection des connexions
   
   monkeypatch redirige les connexions SQLite vers la base temporaire.
3. Initialisation du schéma
   
   La fonction initialize() crée les tables nécessaires.
4. Exécution du test
   
   FastAPI reçoit la requête HTTP et interroge la base temporaire.
5. Nettoyage
   
   Le client est fermé, les modifications temporaires sont isolées et le répertoire sera nettoyé par Pytest.