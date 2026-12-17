% IS Lab 3, main task: RBF network (1 input - 2 Gaussians - 1 linear output)
% Centres and radii are chosen manually; output weights w1, w2, w0 are trained
% with the perceptron-style (delta rule) update. Base MATLAB only.
clear; close all; clc;

%% 1. Data
x = 0.1:1/22:1;                                        % 20 points
d = (1 + 0.6*sin(2*pi*x/0.7) + 0.3*sin(2*pi*x)) / 2;   % desired output

%% 2. Manually chosen Gaussian parameters: F = exp(-(x-c)^2/(2*r^2))
c1 = 0.2;   r1 = 0.2;
c2 = 0.9;   r2 = 0.2;

%% 3. Training of the output layer: y = w1*F1 + w2*F2 + w0
w1 = randn(1);  w2 = randn(1);  w0 = randn(1);         % random start
eta = 0.1;                                             % 0 < eta < 1
epochs = 20000;
mse = zeros(epochs,1);
for ep = 1:epochs
    err_sum = 0;
    for i = randperm(numel(x))
        F1 = exp(-(x(i)-c1)^2/(2*r1^2));
        F2 = exp(-(x(i)-c2)^2/(2*r2^2));
        y  = w1*F1 + w2*F2 + w0;
        e  = d(i) - y;
        w1 = w1 + eta*e*F1;
        w2 = w2 + eta*e*F2;
        w0 = w0 + eta*e;
        err_sum = err_sum + e^2;
    end
    mse(ep) = err_sum/numel(x);
end
fprintf('w1 = %.4f, w2 = %.4f, w0 = %.4f\n', w1, w2, w0);
fprintf('Final training MSE: %.3e\n', mse(end));

%% 4. Result on a dense grid
xd = 0:0.005:1;
dd = (1 + 0.6*sin(2*pi*xd/0.7) + 0.3*sin(2*pi*xd)) / 2;
yd = w1*exp(-(xd-c1).^2/(2*r1^2)) + w2*exp(-(xd-c2).^2/(2*r2^2)) + w0;

figure;
subplot(2,1,1); hold on; grid on;
plot(xd, dd, 'b-', 'LineWidth', 1.5);
plot(xd, yd, 'r--', 'LineWidth', 1.5);
plot(x, d, 'ko');
legend('Desired function','RBF output','Training points','Location','best');
xlabel('x'); ylabel('y'); title('RBF network approximation');
subplot(2,1,2); semilogy(mse); grid on;
xlabel('Epoch'); ylabel('MSE'); title('Training error');
