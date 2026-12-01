import unittest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import services
from models import Base


class UserAuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(self.engine)
        self.db = sessionmaker(bind=self.engine)()

    def tearDown(self):
        self.db.close()
        self.engine.dispose()

    def test_public_registration_cannot_create_privileged_users(self):
        with self.assertRaises(PermissionError):
            services.create_user(
                self.db, "New Officer", "officer@example.com", "SecurePass1",
                role="officer",
            )

        self.assertEqual(self.db.query(services.User).count(), 0)

    def test_admin_can_create_officer_and_citizen_can_register(self):
        admin = services._create_user(
            self.db, "Admin User", "admin@example.com", "SecurePass1", "admin",
        )

        officer = services.create_user(
            self.db, "New Officer", "officer@example.com", "SecurePass1",
            role="officer", actor_id=admin.id,
        )
        citizen = services.create_user(
            self.db, "New Citizen", "citizen@example.com", "SecurePass1",
        )

        self.assertEqual(officer.role, "officer")
        self.assertEqual(citizen.role, "citizen")


if __name__ == "__main__":
    unittest.main()
