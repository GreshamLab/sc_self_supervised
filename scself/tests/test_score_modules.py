"""
Generated with cursor/claude-3.5-sonnet and then fixed to actually work
"""


import unittest
import numpy as np
import scipy.sparse as sps
import anndata as ad
import pandas as pd
import numpy.testing as npt
from scself.scaling import TruncMinMaxScaler
from scself._modules.score_modules import (
    score_all_modules,
    score_all_submodules,
    module_score,
    regress_out_to_residuals
)

class TestModuleScoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Create test data
        np.random.seed(42)
        n_obs = 100
        n_vars = 50
        
        # Create expression matrix with some clear patterns
        cls.X = np.random.negative_binomial(20, 0.3, (n_obs, n_vars))
        cls.n_counts = cls.X.sum(axis=1)
        
        # Create module assignments
        cls.modules = np.repeat(['A', 'B', 'C'], n_vars // 3 + 2)[:n_vars]
        
        # Create AnnData object
        cls.adata = ad.AnnData(
            X=cls.X,
            var={"gene_module": cls.modules}
        )
        
        # Create sparse version
        cls.adata_sparse = ad.AnnData(
            X=sps.csr_matrix(cls.X),
            var={"gene_module": cls.modules}
        )

    def test_regress_out_to_residuals(self):

        scores = module_score(
            self.adata,
            self.adata.var_names
        )

        resids = regress_out_to_residuals(
            self.n_counts,
            scores
        )

        from scipy.stats import linregress

        _regress = linregress(
            self.n_counts,
            scores
        )
        _yhat = self.n_counts * _regress.slope + _regress.intercept
        _test_resids = scores - _yhat

        npt.assert_allclose(
            _test_resids.reshape(-1, 1),
            resids
        )

    def test_basic_scoring(self):
        """Test basic module scoring functionality"""
        result = score_all_modules(self.adata.copy())
        
        self.assertIn('gene_module_score', result.obsm)
        self.assertIn('gene_module_score_corrcoef', result.uns)
        self.assertEqual(result.obsm['gene_module_score'].shape[1], 3)  # A, B, C modules
        
    def test_sparse_scoring(self):
        """Test module scoring with sparse input"""
        result = score_all_modules(self.adata_sparse.copy())
        
        dense_result = score_all_modules(self.adata.copy())
        npt.assert_allclose(
            result.obsm['gene_module_score'],
            dense_result.obsm['gene_module_score'],
            rtol=1e-5
        )

    def test_sparse_scoring_regress_counts(self):
        """Test module scoring with sparse input"""

        result = score_all_modules(self.adata_sparse.copy(), regress_out_variable=self.n_counts)
        dense_result = score_all_modules(self.adata.copy(), regress_out_variable=self.n_counts)

        npt.assert_allclose(
            result.obsm['gene_module_score'],
            dense_result.obsm['gene_module_score'],
            rtol=1e-5
        )

    def test_sparse_scoring_regress_counts_pbar(self):
        """Test module scoring with sparse input"""

        result = score_all_modules(self.adata_sparse.copy(), regress_out_variable=self.n_counts, pbar=True)
        dense_result = score_all_modules(self.adata.copy(), regress_out_variable=self.n_counts, pbar=True)

        npt.assert_allclose(
            result.obsm['gene_module_score'],
            dense_result.obsm['gene_module_score'],
            rtol=1e-5
        )


    def test_custom_modules(self):
        """Test scoring with explicitly provided modules"""
        custom_modules = ['A', 'C']  # Skip module B
        result = score_all_modules(self.adata.copy(), modules=custom_modules)
        
        self.assertEqual(result.obsm['gene_module_score'].shape[1], 2)
        self.assertEqual(len(result.uns['gene_module_score']), 2)

    def test_obs_mask(self):
        """Test scoring with observation mask"""
        mask = np.zeros(self.adata.n_obs, dtype=bool)
        mask[::2] = True  # Score every other cell
        
        result = score_all_modules(self.adata.copy(), obs_mask=mask)
        
        # Check that masked values are NaN
        self.assertTrue(np.all(np.isnan(result.obsm['gene_module_score'][~mask])))
        self.assertTrue(np.all(~np.isnan(result.obsm['gene_module_score'][mask])))

    def test_custom_layer(self):
        """Test scoring with custom layer"""
        adata = self.adata.copy()
        adata.layers['custom'] = np.random.negative_binomial(20, 0.3, adata.shape)
        
        result = score_all_modules(adata, layer='custom')
        base_result = score_all_modules(adata.copy())
        
        # Scores should be different due to different input values
        self.assertTrue(np.any(np.not_equal(
            result.obsm['gene_module_score'],
            base_result.obsm['gene_module_score']
        )))

    def test_empty_module(self):
        """Test handling of empty modules"""
        adata = self.adata.copy()
        adata.var['gene_module'] = 'A'  # Make all genes module A
        
        result = score_all_modules(adata, modules=['A', 'B'])
        
        # Check B module scores are all NaN
        self.assertTrue(np.all(np.isnan(result.obsm['gene_module_score'][:, 1])))
        
    def test_single_gene_module(self):
        """Test scoring module with single gene"""
        adata = self.adata.copy()
        adata.var['gene_module'] = ['A'] + ['B'] * (adata.shape[1] - 1)
        
        result = score_all_modules(adata)
        
        # Check scores exist for both modules
        self.assertEqual(result.obsm['gene_module_score'].shape[1], 2)

    def test_custom_scaler(self):
        """Test with custom scaler settings"""
        result = score_all_modules(
            self.adata.copy(),
            scaler=TruncMinMaxScaler(quantile_range=(0.1, 0.9))
        )
        
        # Scores should be between 0 and 1
        self.assertTrue(np.all(result.obsm['gene_module_score'] >= 0))
        self.assertTrue(np.all(result.obsm['gene_module_score'] <= 1))

    def test_no_scaling(self):
        """Test without any scaling"""
        result = score_all_modules(self.adata.copy(), scaler=None)
        
        # Raw scores should be different from scaled scores
        base_result = score_all_modules(self.adata.copy())
        self.assertTrue(np.any(np.not_equal(
            result.obsm['gene_module_score'],
            base_result.obsm['gene_module_score']
        )))

    def test_custom_clipping(self):
        """Test with custom clipping values"""
        clip_range = (-5, 5)
        result = score_all_modules(self.adata.copy(), clipping=clip_range)
        
        # Check scores are within clipping range
        self.assertTrue(np.all(result.obsm['gene_module_score'] >= clip_range[0]))
        self.assertTrue(np.all(result.obsm['gene_module_score'] <= clip_range[1]))

    def test_invalid_inputs(self):
        """Test error handling for invalid inputs"""
        # Test invalid layer
        with self.assertRaises(KeyError):
            score_all_modules(self.adata.copy(), layer='nonexistent')
            
        # Test invalid module column
        with self.assertRaises(KeyError):
            score_all_modules(self.adata.copy(), module_column='nonexistent')
            
        # Test invalid module list
        result = score_all_modules(self.adata.copy(), modules=['nonexistent']) 

        self.assertTrue(np.all(np.isnan(result.obsm['gene_module_score'])))


class TestRegressOut(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(10)
        cls.n_obs = 200
        cls.n_vars = 30

        # Expression scales with a per-cell depth factor so that
        # module scores are strongly correlated with depth
        cls.depth = rng.uniform(0.5, 2.0, cls.n_obs)
        cls.X = rng.poisson(
            10 * cls.depth[:, None],
            (cls.n_obs, cls.n_vars)
        ).astype(float)

        cls.modules = np.repeat(['A', 'B', 'C'], cls.n_vars // 3)

        cls.adata = ad.AnnData(
            X=cls.X,
            var=pd.DataFrame(
                {'gene_module': cls.modules},
                index=[f'g{i}' for i in range(cls.n_vars)]
            ),
            obs=pd.DataFrame(
                {'depth': cls.depth},
                index=[f'c{i}' for i in range(cls.n_obs)]
            )
        )

    def _scores(self, adata=None, **kwargs):
        if adata is None:
            adata = self.adata.copy()
        return score_all_modules(adata, **kwargs).obsm['gene_module_score']

    def test_residuals_known_line(self):
        x = np.arange(10, dtype=float)
        noise = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1], dtype=float)
        y = 3 * x + 2 + noise

        resids = regress_out_to_residuals(x, y)

        self.assertEqual(resids.shape, (10, 1))
        npt.assert_allclose(resids.sum(), 0, atol=1e-10)
        npt.assert_allclose(np.dot(resids.ravel(), x), 0, atol=1e-10)

    def test_residuals_exact_fit(self):
        x = np.linspace(-1, 1, 20)
        resids = regress_out_to_residuals(x, 5 * x - 3)
        npt.assert_allclose(resids, 0, atol=1e-12)

    def test_residuals_matches_lstsq(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=50)
        y = rng.normal(size=50) + x

        design = np.column_stack([np.ones_like(x), x])
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)

        npt.assert_allclose(
            regress_out_to_residuals(x, y).ravel(),
            y - design @ beta
        )

    def test_residuals_accepts_column_vectors_and_pandas(self):
        x = np.arange(10, dtype=float)
        y = x ** 2
        expected = regress_out_to_residuals(x, y)

        npt.assert_allclose(
            regress_out_to_residuals(x.reshape(-1, 1), y.reshape(-1, 1)),
            expected
        )
        npt.assert_allclose(
            regress_out_to_residuals(pd.Series(x), y),
            expected
        )
        npt.assert_allclose(
            regress_out_to_residuals(list(x), y),
            expected
        )

    def test_residuals_nonfinite_excluded(self):
        x = np.arange(10, dtype=float)
        y = 2 * x + np.array([1, -1] * 5, dtype=float)

        x_nan = x.copy()
        x_nan[3] = np.nan
        y_nan = y.copy()
        y_nan[7] = np.nan

        resids = regress_out_to_residuals(x_nan, y_nan).ravel()
        keep = np.ones(10, dtype=bool)
        keep[[3, 7]] = False

        self.assertTrue(np.all(np.isnan(resids[~keep])))
        npt.assert_allclose(
            resids[keep],
            regress_out_to_residuals(x[keep], y[keep]).ravel()
        )

    def test_residuals_all_nan_scores(self):
        resids = regress_out_to_residuals(
            np.arange(10, dtype=float),
            np.full(10, np.nan)
        )
        self.assertEqual(resids.shape, (10, 1))
        self.assertTrue(np.all(np.isnan(resids)))

    def test_residuals_length_mismatch(self):
        with self.assertRaises(ValueError):
            regress_out_to_residuals(np.arange(5), np.arange(6))

    def test_scores_uncorrelated_with_predictor(self):
        raw = self._scores()
        regressed = self._scores(regress_out_variable=self.depth)

        for i in range(raw.shape[1]):
            self.assertGreater(np.corrcoef(raw[:, i], self.depth)[0, 1], 0.5)
            # Not exactly zero because the scaler clips at quantiles
            npt.assert_allclose(
                np.corrcoef(regressed[:, i], self.depth)[0, 1],
                0,
                atol=0.01
            )

    def test_scores_are_rescaled_residuals(self):
        regressed = self._scores(regress_out_variable=self.depth)

        for i, mod in enumerate(['A', 'B', 'C']):
            raw = module_score(
                self.adata,
                self.adata.var_names[self.modules == mod]
            )
            expected = TruncMinMaxScaler().fit_transform(
                regress_out_to_residuals(self.depth, raw)
            ).ravel()
            npt.assert_allclose(regressed[:, i], expected)

        self.assertTrue(np.all(regressed >= 0))
        self.assertTrue(np.all(regressed <= 1))

    def test_predictor_types(self):
        expected = self._scores(regress_out_variable=self.depth)

        for predictor in (
            self.adata.obs['depth'],
            self.depth.tolist(),
            self.depth.reshape(-1, 1)
        ):
            npt.assert_allclose(
                self._scores(regress_out_variable=predictor),
                expected
            )

    def test_obs_mask(self):
        mask = np.zeros(self.n_obs, dtype=bool)
        mask[::3] = True

        for predictor in (self.depth, self.adata.obs['depth']):
            scores = self._scores(
                obs_mask=mask,
                regress_out_variable=predictor
            )

            self.assertTrue(np.all(np.isnan(scores[~mask])))
            self.assertFalse(np.any(np.isnan(scores[mask])))

            # Regression should be fit on only the masked observations
            subset = self._scores(
                adata=self.adata[mask].copy(),
                regress_out_variable=self.depth[mask]
            )
            npt.assert_allclose(scores[mask], subset)

    def test_no_scaler(self):
        scores = self._scores(scaler=None, regress_out_variable=self.depth)

        for i, mod in enumerate(['A', 'B', 'C']):
            raw = module_score(
                self.adata,
                self.adata.var_names[self.modules == mod],
                scaler=None
            )
            npt.assert_allclose(
                scores[:, i],
                regress_out_to_residuals(self.depth, raw).ravel()
            )
            npt.assert_allclose(
                np.corrcoef(scores[:, i], self.depth)[0, 1],
                0,
                atol=1e-10
            )

    def test_uninstantiated_scaler(self):
        npt.assert_allclose(
            self._scores(
                scaler=TruncMinMaxScaler,
                regress_out_variable=self.depth
            ),
            self._scores(regress_out_variable=self.depth)
        )

    def test_empty_module(self):
        scores = self._scores(
            modules=['A', 'Z'],
            regress_out_variable=self.depth
        )
        self.assertFalse(np.any(np.isnan(scores[:, 0])))
        self.assertTrue(np.all(np.isnan(scores[:, 1])))

    def test_nan_predictor(self):
        depth = self.depth.copy()
        depth[0] = np.nan

        scores = self._scores(regress_out_variable=depth)

        self.assertTrue(np.all(np.isnan(scores[0])))
        self.assertFalse(np.any(np.isnan(scores[1:])))

    def test_constant_predictor(self):
        with self.assertRaises(ValueError):
            self._scores(regress_out_variable=np.ones(self.n_obs))

    def test_wrong_length_predictor(self):
        with self.assertRaises(ValueError):
            self._scores(regress_out_variable=self.depth[:10])

    def test_fit_scaler_false(self):
        scaler = TruncMinMaxScaler().fit(self.X[:, self.modules == 'A'])
        with self.assertRaises(ValueError):
            self._scores(
                modules=['A'],
                scaler=scaler,
                fit_scaler=False,
                regress_out_variable=self.depth
            )

    def test_submodules(self):
        adata = self.adata.copy()
        adata.var['gene_module'] = np.repeat([0, 1, 2], self.n_vars // 3)
        adata.var['gene_submodule'] = np.tile([0, 1], self.n_vars // 2)
        score_all_modules(adata)

        scores = score_all_submodules(
            adata,
            regress_out_variable=adata.obs['depth']
        ).obsm['gene_submodule_score']

        self.assertEqual(scores.shape, (self.n_obs, 6))
        for i in range(scores.shape[1]):
            npt.assert_allclose(
                np.corrcoef(scores[:, i], self.depth)[0, 1],
                0,
                atol=0.01
            )
