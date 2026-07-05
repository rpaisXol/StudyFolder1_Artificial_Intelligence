import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, LeakyReLU, Reshape, BatchNormalization, Input, Flatten
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import initializers

# 생성자 모델 정의
def build_generator(input_dim):
    model = Sequential()
    model.add(Dense(256, input_dim=input_dim))
    model.add(LeakyReLU(alpha=0.2))
    model.add(BatchNormalization(momentum=0.8))
    model.add(Dense(2, activation='tanh'))

    return model

# 판별자 모델 정의
def build_discriminator(input_dim):
    model = Sequential()
    model.add(Dense(256, input_dim=input_dim))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Dense(1, activation='sigmoid'))
    model.add(BatchNormalization(momentum=0.8))

    return model

# GAN 모델 정의
def build_gan(generator, discriminator):
    discriminator.trainable = False
    model = Sequential()
    model.add(generator)
    model.add(discriminator)
    return model

# GAN 모델 및 생성자, 판별자 컴파일
latent_dim = 10
generator = build_generator(latent_dim)
discriminator = build_discriminator(2)
gan = build_gan(generator, discriminator)
discriminator.compile(optimizer=Adam(0.0022, 0.5), loss='binary_crossentropy', metrics=['accuracy'])
gan.compile(optimizer=Adam(0.0022, 0.5), loss='binary_crossentropy')

# 가짜 샘플 생성 함수
def generate_fake_samples(generator, latent_dim, n_samples):
    latent_points = np.random.randn(latent_dim * n_samples).reshape(n_samples, latent_dim)
    return generator.predict(latent_points)

# 실제 데이터 생성 함수
def generate_real_samples(n_samples):
    X1 = np.random.randn(n_samples) + 5
    X2 = np.random.randn(n_samples) + 5
    return np.vstack((X1, X2)).T

# GAN 학습 함수
def train_gan(generator, discriminator, gan, latent_dim, n_epochs=1000, n_batch=128):
    for epoch in range(n_epochs):
        # 실제 데이터
        X_real = generate_real_samples(n_batch)
        y_real = np.ones((n_batch, 1))

        # 판별자 훈련
        d_loss_real = discriminator.train_on_batch(X_real, y_real)

        # 가짜 데이터
        X_fake = generate_fake_samples(generator, latent_dim, n_batch)
        y_fake = np.zeros((n_batch, 1))

        # 판별자 훈련
        d_loss_fake = discriminator.train_on_batch(X_fake, y_fake)

        # 생성자 훈련
        X_gan = np.random.randn(latent_dim * n_batch).reshape(n_batch, latent_dim)
        y_gan = np.ones((n_batch, 1))
        g_loss = gan.train_on_batch(X_gan, y_gan)

        # 결과 출력
        if epoch % 1000 == 0:
            print(f'Epoch {epoch}, \
                    D Loss Real: {d_loss_real[0]}, \
                    D Loss Fake: {d_loss_fake[0]}, \
                    G Loss: {g_loss}'
                ) 

# GAN 모델 학습
train_gan(generator, discriminator, gan, latent_dim)

# 생성된 데이터 및 실제 데이터 시각화
generated_samples = generate_fake_samples(generator, latent_dim, 1000)
real_samples = generate_real_samples(1000)

plt.scatter(real_samples[:, 0], real_samples[:, 1], color='blue', alpha=0.5, label='Real Data')
plt.scatter(generated_samples[:, 0], generated_samples[:, 1], color='red', alpha=0.5, label='Generated Data')
plt.legend()
plt.title('GAN Generated vs Real Data')
plt.show()

"""
GAN의 성능이 좋은면 파란색의 학습 데이터와 유사한 패턴의 붉은색 생성 데이터가 만들어진다.
좋은 장비에서 Learning_rate, Epoch, alpha, batch_size 등을 조절하여 더 좋은 결과를 얻을 수 있다.
랜덤 숫자로 학습하기 때문에 코스 수정 없이 재수행하면 붉은색의 분포가 바뀐다.
출력 데이터가 안정적으로 유지되도록 조정하길 바란다.
"""