from werkzeug.security import generate_password_hash
USER_DB = {
    "test@healthify.com": generate_password_hash("P@ssw0rd@123"),
    "alice@example.com": generate_password_hash("strongerPass!"),
}
