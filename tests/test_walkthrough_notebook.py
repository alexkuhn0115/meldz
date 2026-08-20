import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "examples" / "jwst_single_spectrum_walkthrough.ipynb"
README = ROOT / "README.md"


class WalkthroughNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads(NOTEBOOK.read_text())
        cls.text = "\n".join(
            "".join(cell.get("source", [])) for cell in cls.notebook["cells"]
        )

    def test_distinguishes_public_legacy_input_from_current_model(self):
        self.assertIn("legacy public `.dat`", self.text)
        self.assertIn("current revision defaults", self.text)
        self.assertIn("Grizli `spec1D.fits`", self.text)

    def test_documents_current_prior_and_constraint_structure(self):
        self.assertIn("PASSAGE core", self.text)
        self.assertIn("ratio_constraints", self.text)
        self.assertIn("Strong feature prior", self.text)
        self.assertIn("Weak feature prior", self.text)

    def test_does_not_call_current_defaults_manuscript_defaults(self):
        self.assertNotIn("constructs the manuscript JWST defaults", self.text)

    def test_readme_labels_legacy_input_and_current_model(self):
        readme = README.read_text()
        self.assertIn("legacy public `.dat` input", readme)
        self.assertIn("current revision model", readme)


if __name__ == "__main__":
    unittest.main()
