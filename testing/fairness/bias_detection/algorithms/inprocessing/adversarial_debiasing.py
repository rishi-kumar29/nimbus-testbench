import numpy as np
import tensorflow as tf
from logging import warning
from ..transformer import Transformer

class AdversarialDebiasing(Transformer):
    def __init__(self,
                 unprivileged_groups,
                 privileged_groups,
                 scope_name,
                 sess=None,
                 seed=None,
                 adversary_loss_weight=0.1,
                 num_epochs=50,
                 batch_size=128,
                 classifier_num_hidden_units=200,
                 debias=True):
        super(AdversarialDebiasing, self).__init__(
            unprivileged_groups=unprivileged_groups,
            privileged_groups=privileged_groups)

        self.scope_name = scope_name
        self.seed = seed
        if self.seed is not None:
            tf.random.set_seed(self.seed)
            np.random.seed(self.seed)

        self.unprivileged_groups = unprivileged_groups
        self.privileged_groups = privileged_groups
        if len(self.unprivileged_groups) > 1 or len(self.privileged_groups) > 1:
            raise ValueError("Only one unprivileged_group or privileged_group supported.")
        
        self.protected_attribute_name = list(self.unprivileged_groups[0].keys())[0]

        self.adversary_loss_weight = adversary_loss_weight
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.classifier_num_hidden_units = classifier_num_hidden_units
        self.debias = debias
        
        self.classifier_model = None
        self.adversary_model = None

    def _build_classifier(self, n_features):
        inputs = tf.keras.Input(shape=(n_features,))
        x = tf.keras.layers.Dense(self.classifier_num_hidden_units, activation='relu')(inputs)
        x = tf.keras.layers.Dropout(0.2)(x)
        logits = tf.keras.layers.Dense(1, activation=None)(x)
        output = tf.keras.layers.Activation('sigmoid')(logits)
        return tf.keras.Model(inputs=inputs, outputs=[output, logits])

    def _build_adversary(self):
        inputs = tf.keras.Input(shape=(3,)) 
        logits = tf.keras.layers.Dense(1, activation=None)(inputs)
        output = tf.keras.layers.Activation('sigmoid')(logits)
        return tf.keras.Model(inputs=inputs, outputs=[output, logits])

    def fit(self, dataset):
        X_train = dataset.features.astype(np.float32)
        y_train = dataset.labels.copy()
        
        y_train[(dataset.labels == dataset.favorable_label).ravel(), 0] = 1.0
        y_train[(dataset.labels == dataset.unfavorable_label).ravel(), 0] = 0.0
        y_train = y_train.astype(np.float32)

        prot_idx = dataset.protected_attribute_names.index(self.protected_attribute_name)
        p_train = dataset.protected_attributes[:, prot_idx].reshape(-1, 1).astype(np.float32)

        self.classifier_model = self._build_classifier(X_train.shape[1])
        self.adversary_model = self._build_adversary()

        clf_opt = tf.keras.optimizers.Adam(learning_rate=0.001)
        adv_opt = tf.keras.optimizers.Adam(learning_rate=0.001)

        dataset_tf = tf.data.Dataset.from_tensor_slices((X_train, y_train, p_train))
        dataset_tf = dataset_tf.shuffle(buffer_size=1024).batch(self.batch_size)

        for epoch in range(self.num_epochs):
            for step, (x_batch, y_batch, p_batch) in enumerate(dataset_tf):
                
                with tf.GradientTape(persistent=True) as tape:
                    y_pred, y_logits = self.classifier_model(x_batch, training=True)
                    clf_loss = tf.reduce_mean(
                        tf.nn.sigmoid_cross_entropy_with_logits(labels=y_batch, logits=y_logits)
                    )

                    s = tf.sigmoid((1.0 + tf.abs(tf.constant(1.0))) * y_logits)
                    
                    adv_input = tf.concat([s, s * y_batch, s * (1.0 - y_batch)], axis=1)
                    p_pred, p_logits = self.adversary_model(adv_input, training=True)
                    
                    adv_loss = tf.reduce_mean(
                        tf.nn.sigmoid_cross_entropy_with_logits(labels=p_batch, logits=p_logits)
                    )

                if self.debias:
                    adv_grads = tape.gradient(adv_loss, self.adversary_model.trainable_variables)
                    adv_opt.apply_gradients(zip(adv_grads, self.adversary_model.trainable_variables))

                clf_grads_pure = tape.gradient(clf_loss, self.classifier_model.trainable_variables)
                
                if self.debias:
                    adv_grads_wrt_clf = tape.gradient(adv_loss, self.classifier_model.trainable_variables)
                    
                    final_grads = []
                    for g_clf, g_adv in zip(clf_grads_pure, adv_grads_wrt_clf):
                        if g_adv is None: 
                            final_grads.append(g_clf)
                            continue
                            
                        unit_adv = g_adv / (tf.norm(g_adv) + np.finfo(np.float32).tiny)
                        g_clf_ortho = g_clf - tf.reduce_sum(g_clf * unit_adv) * unit_adv
                        g_final = g_clf_ortho - self.adversary_loss_weight * g_adv
                        final_grads.append(g_final)
                    
                    clf_opt.apply_gradients(zip(final_grads, self.classifier_model.trainable_variables))
                else:
                    clf_opt.apply_gradients(zip(clf_grads_pure, self.classifier_model.trainable_variables))
                
                del tape

        return self

    def predict(self, dataset):
        X_test = dataset.features.astype(np.float32)
        y_pred_prob, _ = self.classifier_model(X_test, training=False)
        y_pred_prob = y_pred_prob.numpy()

        dataset_new = dataset.copy(deepcopy=True)
        dataset_new.scores = y_pred_prob
        dataset_new.labels = (y_pred_prob > 0.5).astype(np.float64)

        temp_labels = dataset_new.labels.copy()
        temp_labels[(dataset_new.labels == 1.0).ravel(), 0] = dataset.favorable_label
        temp_labels[(dataset_new.labels == 0.0).ravel(), 0] = dataset.unfavorable_label
        dataset_new.labels = temp_labels

        return dataset_new